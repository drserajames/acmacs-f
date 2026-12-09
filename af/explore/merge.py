"""The merged table an explore arm maps, with what was merged checked BEFORE a relax is paid for.

Explore makes two merges of the same dataset — the base config's and the variant's — and compares
the maps they lead to. The merge itself is production's: `af.chain.engine.merge_all_tables`, the
one a `merge_all` chain's single step uses, so an explore arm's input is the same object a real
map's is, and a variant that changes the merge changes it the same way.

Why acceptance first (`af.chain.roundmerge`'s habit, and the reason it is worth copying): the
merge of a lab's whole history is the expensive part of an explore run on a big map, and a map
relaxed from the wrong tables is worse than no map, because its numbers look ordinary. So each
arm records what it merged — the tables in order, the layer count, antigens and sera, and what
every rule removed — and the two arms are compared on that record before either is optimised. A
variant that was meant to change the merge and did not, or that changed it in a way nobody asked
for, is then a refusal with counts, not a figure to interpret.

Explore reads tables from the store and writes nothing into it: `inputs_dir` (the charts made
from store tables) is the run's own scratch area.
"""

from __future__ import annotations

import logging
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from af.chain.config import ChainConfig, load_chain_config
from af.chain.engine import MergedTables, merge_all_tables
from af.explore.overlay import Overlay, write_effective


class ExploreError(RuntimeError):
    """An explore run cannot go on (refused before anything expensive)."""


@dataclass(frozen=True)
class Arm:
    """One side of a comparison: a config, what it merged, and what that cost."""

    label: str  # "base" or "variant"
    config: Path  # the effective config this arm was built from
    cfg: ChainConfig
    merged: MergedTables
    cpu_seconds: float
    record: dict[str, Any] = field(default_factory=dict)


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def chain_config(path: Path, work: Path, store: Path) -> ChainConfig:
    """A chain config as production reads it, with the inputs dir in the explore work area.

    `merge_all` only, for now: a stepped chain's steps each merge one table and carry a layout,
    so comparing two of them is a different (and larger) job than comparing two merges. An
    explore run on one is refused rather than half-supported.
    """
    cfg = load_chain_config(path, inputs_dir=work / "inputs", tables_store=store)
    if not cfg.options.merge_all:
        raise ExploreError(
            f"{path}: explore makes one merged map per arm, so it needs [options] merge_all ="
            " true; this config is a stepped chain (explore for those comes after TC1)"
        )
    return cfg


def merge_arm(label: str, config: Path, work: Path, store: Path) -> Arm:
    """Merge one arm's tables, timed, and record what went in."""
    cfg = chain_config(config, work, store)
    started = _cpu()
    logging.info("%s: merging %d tables", label, len(cfg.tables))
    merged = merge_all_tables(cfg)
    cpu = _cpu() - started
    arm = Arm(label, config, cfg, merged, cpu, merge_record(cfg, merged))
    logging.info(
        "%s: %d antigens + %d sera, %d layers, %.1f CPU-s",
        label,
        arm.record["antigens"],
        arm.record["sera"],
        arm.record["layers"],
        cpu,
    )
    return arm


def merge_record(cfg: ChainConfig, merged: MergedTables) -> dict[str, Any]:
    """What this arm merged: the acceptance record, and what the comparison page quotes.

    Counts carry their unit, and every rule's effect is counted with the table it applied to, so
    "the variant changed the merge" can be shown rather than asserted.
    """
    chart = merged.chart
    return {
        "tables": [t.table_id for t in cfg.tables],
        "n_tables": len(cfg.tables),
        "antigens": chart.n_antigens,
        "sera": chart.n_sera,
        "points": chart.n_antigens + chart.n_sera,
        "layers": len(chart.titres.layers),
        "removed_points_by_table": {k: len(v) for k, v in merged.removed.items() if v},
        "removed_by_sequence_by_table": {k: len(v) for k, v in merged.by_sequence.items() if v},
        "dropped_cells": len(merged.dropped),
        "column_basis_adjustments": merged.adjustments,
        "merge_outcomes": (
            {str(k): v for k, v in merged.report.outcomes.items()} if merged.report else {}
        ),
    }


def check_one_layer_per_table(arm: Arm) -> None:
    """A merge_all chart carries one layer per merged table. Checked before a relax, as
    `af.chain.roundmerge`'s `[acceptance] expected_sources` is: a layer count that does not
    match the table list means the merge is not of the tables the config names."""
    if arm.record["layers"] != arm.record["n_tables"]:
        raise ExploreError(
            f"{arm.label}: {arm.record['n_tables']} tables merged to"
            f" {arm.record['layers']} layers; expected one layer per table"
        )


def compare_merges(base: Arm, variant: Arm) -> dict[str, Any]:
    """How the two arms' merges differ, in counts WITH names, before any map is made.

    Names are listed in full for the small differences a variant usually makes, and truncated
    with a count when a variant changes the composition wholesale (a window, say), because the
    page is a comparison, not a dump. `names_truncated` says when that happened.
    """
    out: dict[str, Any] = {"same_tables": base.record["tables"] == variant.record["tables"]}
    for what in ("tables",):
        b, v = set(base.record[what]), set(variant.record[what])
        out[f"{what}_only_base"] = sorted(b - v)
        out[f"{what}_only_variant"] = sorted(v - b)
    for what in ("antigens", "sera", "points", "layers", "n_tables", "dropped_cells"):
        out[what] = {"base": base.record[what], "variant": variant.record[what]}
    out["points_changed"] = base.record["points"] != variant.record["points"]
    return out


def compare_tables(base: Arm, variant: Arm, *, names: int = 40) -> dict[str, Any]:
    """What the variant did to the merged TABLE: rows and sera gained and lost, and titres changed.

    This is the half of the comparison that does not depend on the optimiser at all, and it is
    read first: a map that moved because the table changed has a cause, and a map that moved
    while the table is identical has moved for want of one. Rows and sera are listed by name
    (`name_the_rows`), and the titres are counted over the cells both arms hold, paired by
    identity — never by index (design rule 2), since a variant usually changes the composition.

    `cells_compared` is the denominator every titre count is read against: a large
    `titres_changed` over a small shared block says something different from the same number
    over the whole table.
    """
    from af.chain.reference import composition

    v_chart, b_chart = variant.merged.chart, base.merged.chart
    pairs = composition(v_chart, b_chart)
    ag, sr = pairs.pop("_pairs")
    changed: list[dict[str, Any]] = []
    cells = 0
    for v_i, b_i in sorted(ag.items()):
        for v_j, b_j in sorted(sr.items()):
            cells += 1
            v_t = v_chart.titres.table[v_i][v_j]
            b_t = b_chart.titres.table[b_i][b_j]
            if v_t != b_t:
                changed.append(
                    {
                        "antigen": v_chart.antigens[v_i].name,
                        "serum": v_chart.sera[v_j].name,
                        "base": str(b_t),
                        "variant": str(v_t),
                    }
                )
    # Base rows that were neither paired nor unique to the base by name. Nearly always that
    # means an ambiguous identity key — one designation standing for several preparations, so
    # the pairing can match it to no single partner. On the real vidrl h1pdm map it is 2
    # antigens of 13,075, one key shared by 8, and it is most of why the control arm does not
    # land exactly on the published map. Counted because "13,073 paired, 0 rows unique to
    # either arm" out of 13,075 otherwise leaves a reader to find the missing two.
    #
    # Said exactly, because the two differences are over NAMES and the totals over ROWS: where
    # a name covers several rows, a row the variant removed also lands here rather than in
    # `only_base`. Either way it is a row no comparison could use, which is what the count is
    # for; it is not a claim that both arms hold it.
    b_ag = {a.name for a in b_chart.antigens}
    v_ag = {a.name for a in v_chart.antigens}
    b_sr = {s.name for s in b_chart.sera}
    v_sr = {s.name for s in v_chart.sera}
    ambiguous_ag = b_chart.n_antigens - len(ag) - len(b_ag - v_ag)
    ambiguous_sr = b_chart.n_sera - len(sr) - len(b_sr - v_sr)
    return {
        "antigens_paired": len(ag),
        "sera_paired": len(sr),
        "antigens_unpairable": ambiguous_ag,
        "sera_unpairable": ambiguous_sr,
        "antigen_rows_only_base": _named(sorted(b_ag - v_ag), names),
        "antigen_rows_only_variant": _named(sorted(v_ag - b_ag), names),
        "sera_only_base": _named(sorted(b_sr - v_sr), names),
        "sera_only_variant": _named(sorted(v_sr - b_sr), names),
        "cells_compared": cells,
        "titres_changed": len(changed),
        "titres": _named(changed, names),
    }


def _named(items: list[Any], limit: int) -> dict[str, Any]:
    """A count with its names, truncated with the count kept, so a count is never nameless."""
    return {
        "count": len(items),
        "names": items[:limit],
        "truncated": max(0, len(items) - limit),
    }


def effective_configs(result: Overlay, work: Path) -> tuple[Path, Path]:
    """Write both arms' configs into the work area, and nowhere else.

    The CONTROL arm is the base config put through the same overlay with an empty variant, so
    both arms are written by one code path and differ only by the variant's keys: a difference
    the comparison then shows is the variant's, not the writer's. Every file this makes goes
    under `work` — a data repo is read-only to an explore run, and `write_effective` refuses a
    path with a `chains/` directory above it anyway.
    """
    from af.explore.overlay import overlay as _overlay

    empty = work / "configs" / "empty-variant.toml"
    empty.parent.mkdir(parents=True, exist_ok=True)
    empty.write_text("")  # a variant that states nothing: the base, pinned the same way
    # The control gets `common` (the window) too: without it the arms would merge different
    # tables and the comparison would be of two datasets, not of one change.
    control = _overlay(result.base, empty, common=result.common)
    base_path = write_effective(control, work / "configs" / "base.toml")
    variant_path = write_effective(result, work / "configs" / "variant.toml")
    return base_path, variant_path


def timed_merges(result: Overlay, work: Path, store: Path) -> tuple[Arm, Arm, dict[str, Any]]:
    """Both arms merged and checked, with the comparison of what they merged."""
    base_path, variant_path = effective_configs(result, work)
    base = merge_arm("base", base_path, work / "base", store)
    variant = merge_arm("variant", variant_path, work / "variant", store)
    for arm in (base, variant):
        check_one_layer_per_table(arm)
    return base, variant, compare_merges(base, variant)


def write_log(path: Path, text: str) -> None:
    """Append a line with a timestamp; an explore run keeps its own log beside its output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {text}\n")
