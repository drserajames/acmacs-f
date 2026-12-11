"""Round merge: one map per round, made the way the older pipeline made a round's local merge.

    python -m af.chain.roundmerge <round.toml> <run.toml>

Some of a round's maps were never chains: each round merged that folder's sources at once and
relaxed the result. The sources are an optional previous round's map plus an EXPLICIT, ORDERED
list of store table ids. Repeats are allowed and kept: the older pipeline appended tables the
previous map already held, and the map it made depends on that, so af reproduces it bug for bug.
The list is never a glob or a date range (design rules 2 and 6): what is merged is written down.

Three shapes, each named in the file (`shape`), each deciding the merge and the relax:

=====================  ========  ===========  =============================================
shape                  previous  merge        relax (`starts` maps)
=====================  ========  ===========  =============================================
tables-scratch         no        simple       random starts
previous-incremental   yes       incremental  incremental starts: the previous layout kept,
                                              new points random
previous-simple        yes       simple       random starts
=====================  ========  ===========  =============================================

Why a module of its own rather than a new kind of chain step: a chain's config is a date-ordered
selection of distinct tables (ChainConfig refuses repeats and out-of-order lists) and its steps
merge one table each; a round merge is neither. Rather than loosen those checks for every chain,
this module has its own config and drives the chain ENGINE's parts unchanged: step 0 is the
engine's own seed step (`_first_step`: the previous map bridged to the store's identities, its
projection chosen and checked, exactly as a seeded chain's), and the one merge step uses the
engine's Mapper, seeding, projections, basins and diagnostics, with `merge_many` doing the merge.
Steps run through `af.pipeline`, so an unchanged round reruns nothing; the result is written as a
chain.json (`mode = "round_merge"`) so the review page and `publish_chain` take it as they are.

Acceptance (recorded, and fatal when it fails, before any relax is paid for): the merged chart's
source list is the previous map's sources followed by each listed table's, in the listed order,
one layer per source, and its length is `[acceptance] expected_sources`.

Points left out (`[[select.remove]]`, af.chain.select): applied to the MERGED chart, after
acceptance and before the relax, so the previous map's points are subject to them too. That is
the older pipeline's order (it merged every source, then removed the selected points from the
result). A rule that removes nothing from the merged chart, i.e. from no source, previous map
included, is an error (design rule 1), checked when the file is read; a rule may match some
repeats of a table and not others. Each step records, per rule, the points removed and how many
of them each source (each listed occurrence, and the previous map) holds. Cell drops and
sequence rules remain a chain's.

Column bases (`[[adjust_column_bases]]`, af.chain.adjust): the named adjustments a merge_all map
takes (`remove_forced`, `lower`), applied to the merged chart after `[[select.remove]]` and before
the relax, so the map is made with the bases they leave. merge.ace stays the chart as merged; the
step records what each rule changed, serum by serum, and the rules key the merge step (only when
there are some, so a round without them keeps its steps).

Titre overrides (`[titres] overrides = <file>`, af.chain.titre_overrides, Q605): the named hand
edits a round made to a lab's own tables before merging them (one serum's titres below a value,
or thresholded, made missing), read from a pinned file in the private data repo, applied to each
listed table after the ferret-only policy and before the merge, counted per row. A row finding
its serum in no listed table is refused when the file is read; the applicable rows key the merge
step, and the file's hash is an input of the published version.

The previous map alone: a `previous-simple` round may list no tables (`sources = []`), which maps
the previous round's merged chart again from random starts, with any adjustments applied. That is
what a round does when it keeps the previous round's tables and remakes the map (e.g. with
different column bases). Such a round has no step 0: a seed step exists to carry the previous
map's identities and layout into what follows, and a map from random starts inherits neither, so
the one step reads the previous map itself. Nor does it bridge (refused): there is nothing to pair.
So the previous map need not date every layer, which an older pipeline's incremental map cannot
(its first source is the map it merged onto, one undated source holding all that map's layers).
`expected_sources` is the previous map's own source count; the engine's view holds the dataset's
tables whose dates the previous map's sources name.

An undated previous map with listed tables (Q645, 10 Dec 2026): a `previous-incremental` or
`previous-simple` round that lists tables normally reads one date per layer of the previous map.
When those cannot be read -- an older pipeline's incremental map, or af's remake of one, whose
first source holds many layers -- an UNBRIDGED round (`bridge = false`) takes the map by its
source list instead, as the acceptance does: nothing pairs a table with a layer without a bridge.
The reason is recorded (`previous_undated` in chain.json's config and in step 0). A bridged round,
or one that names `source_dates_from`, still needs a date per layer and is refused.

Orientation IS baked into the coordinates, when the merge is seeded from a previous map:
`[previous_chart] bake_transformation` defaults to True, so the seed step applies that map's
stored transformation to its coordinates (af.chain.seed.bake_transformation, af.chain.engine).
This is the general chain-seed rule of 510d59f (24 Oct 2026) -- every later step sits in the
frame the seed was drawn in -- and it is not specific to a round merge, nor to validation.
Measured on the installed merges (Q428, answered (a) by Sarah, 5 Dec 2026): step 0's layout is
the previous map's DRAWN layout to 8.9e-16, and the two `previous-incremental` merges fit that
drawn layout at -0.93 and -0.42 degrees, against ~180 to its raw one. A `previous-simple` merge
inherits nothing, because it maps from random starts.

The older pipeline reaches the same drawn map by the other route: its incremental merge copies
the previous map's RAW coordinates and carries that map's transformation onto the result as a
setting (`merge.cc merge_projections_type2`). So the two agree on what is DRAWN and differ in
what is STORED -- af's stored layout is already in the drawn frame, the older pipeline's is not.

What the figure draws is a separate choice: af.map orients a map to the PREVIOUS ROUND's map by
a rigid fit (af.map.build.orientation_for), or replays the chart's own transformation under
`defaults.orientation_reference = "recorded"`. Neither reads the `orientation_reference` this
module records, so the baked frame does not reach a page through it.

Example (`.../chains/<lab>/<group>/<variant>.toml`)::

    name = "labx-h9-hi-round"
    seed = 1
    shape = "previous-incremental"
    previous = "../../../references/<round>/<folder>/map.ace"

    [previous_chart]              # as a chain's [seed_chart]
    bridge = true
    drop_serum_id_prefix = "LABX"

    [tables]
    dataset = "labx/h9-hi-turkey-labx"
    sources = ["<table id>", "<table id>", "<table id>"]

    [options]                     # af.chain.config.MapOptions, with `starts` for the one relax
    starts = 1000
    minimum_column_basis = "none"

    [acceptance]
    expected_sources = 12         # the previous map's sources + the listed ones
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import json
import logging
import re
import shutil
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from af.chain import adjust, bridge, select, titre_overrides
from af.chain.adjust import ColumnBasisAdjustment
from af.chain.backend import Optimiser, default_optimiser
from af.chain.config import (
    ChainConfig,
    ChainConfigError,
    MapOptions,
    SeedChart,
    TableRef,
    _require_explicit,
    _sera_policy,
    option_parameters,
    tables_from_directory,
)
from af.chain.diagnostics import group_moves, run_threads, step_diagnostics, two_position_points
from af.chain.engine import (
    BRIDGE_RECORD,
    CHAIN_RECORD,
    CHOSEN,
    STEP_RECORD,
    Mapper,
    SplitStarts,
    StepResult,
    _action,
    _first_step,
    _loop,
    _map_chart,
    _projections,
    _search,
    _sera_summary,
    _step_seed,
    _threads,
    _write_step_record,
    distinct_basins,
    scratch_arrays,
    seed_split,
    step_dir,
)
from af.chain.seed import seed_stress
from af.chain.select import Selection, SeraPolicy
from af.chart.ace import read_chart, read_json, write_chart
from af.chart.merge import (
    ColumnBasisConvention,
    MergeOptions,
    MergeReport,
    MergeType,
    chart_layers,
    incremental_projection,
    merge_many,
)
from af.chart.model import Chart
from af.chart.sera import non_ferret
from af.chart.titre import MergeSettings
from af.pipeline import Pipeline, Step
from af.run.job import Runner
from af.run.local import LocalRunner
from af.util.artefacts import Artefact, sha256_path
from af.util.atomic import write_json_atomic
from af.util.config import load_config, parse_config

log = logging.getLogger(__name__)

MODE = "round_merge"


class RoundMergeError(RuntimeError):
    """A round merge that ran but is not what its config says (acceptance)."""


@dataclass(frozen=True)
class Shape:
    previous: bool  # merges a previous round's map first
    merge: MergeType
    relax: str  # "scratch" (random starts) or "incremental" (the merge's layout, new points random)


SHAPES = {
    "tables-scratch": Shape(False, MergeType.SIMPLE, "scratch"),
    "previous-incremental": Shape(True, MergeType.INCREMENTAL, "incremental"),
    "previous-simple": Shape(True, MergeType.SIMPLE, "scratch"),
}

# MapOptions keys a round file may not set: one relax, one merge, so `starts` replaces the chain's
# two start counts, and the chain-only choices have no meaning here
REFUSED_OPTIONS = ("scratch_starts", "incremental_starts", "merge_all", "step_choice")


# ----------------------------------------------------------------------
# config


@dataclass(frozen=True)
class RoundTables:
    dataset: str
    sources: list[str]  # ORDERED table ids, repeats allowed
    # Read the tables from this directory of `<group>-<date>.ace` files instead of the store
    # (af.chain.config.tables_from_directory, as a chain reads one): a validation round merge
    # (V2, Q562) must merge AD/ae's own tables, never af's stored ones. Off unless stated.
    directory: Path | None = None


@dataclass(frozen=True)
class Acceptance:
    expected_sources: int  # the merged chart's source count: previous map's + listed


@dataclass(frozen=True)
class RoundSettings:
    """The TOML schema. [options] is MapOptions plus `starts`, parsed in `_options`."""

    name: str
    seed: int
    shape: str
    tables: RoundTables
    options: dict[str, Any]
    acceptance: Acceptance
    previous: Path | None = None
    previous_chart: SeedChart | None = None
    # the ferret-only policy and `[[select.remove]]` (applied to the merged chart); drop_cell
    # and by_sequence are a chain's
    select: Selection = field(default_factory=Selection)
    # named column-basis adjustments (af.chain.adjust), applied after [[select.remove]]
    adjust_column_bases: list[ColumnBasisAdjustment] = field(default_factory=list)
    # `[titres] overrides`: the data repo's file of named per-source titre edits (Q605)
    titres: titre_overrides.TitreSettings = field(default_factory=titre_overrides.TitreSettings)


@dataclass
class RoundMergeConfig:
    """A resolved round merge: every listed id found, the previous map's sources counted."""

    name: str
    seed: int
    shape: str
    sources: list[TableRef]  # in the listed order, repeats kept
    options: MapOptions  # the start count sits in the one relax's field, the other is 0
    starts: int
    expected_sources: int
    tables_source: dict[str, str] | None  # the store ref; None when read from `tables_directory`
    dataset: str
    sera_policy: SeraPolicy = field(default_factory=SeraPolicy)
    previous: Path | None = None
    previous_chart: SeedChart | None = None
    previous_sources: int = 0
    # Q645: why the previous map's layers cannot be dated one by one (an older pipeline's
    # incremental map: its first source holds many layers), when an unbridged round takes it by
    # its source list instead; None when every layer has a date
    previous_undated: str | None = None
    remove: list[select.RemoveRule] = field(default_factory=list)  # on the merged chart
    tables_directory: Path | None = None  # [tables] directory, when the tables are read there
    # the store tables a bridge may pair with the previous map's layers: the dataset's tables
    # dated from the previous map's first source on (none earlier can be in it)
    bridge_tables: list[TableRef] = field(default_factory=list)
    column_basis_adjustments: list[ColumnBasisAdjustment] = field(default_factory=list)
    # the named titre edits applied to each listed table before the merge (None: the round has none)
    titre_overrides: titre_overrides.OverrideSet | None = None

    @property
    def kind(self) -> Shape:
        return SHAPES[self.shape]

    @property
    def bridged(self) -> bool:
        return self.previous_chart is not None and self.previous_chart.bridge

    @property
    def previous_only(self) -> bool:
        """The previous map alone, mapped again: no step 0 (module docstring)."""
        return self.kind.previous and not self.sources

    def engine_view(self) -> ChainConfig:
        """The chain engine's view of this round: the previous map as a seeded chain's seed, so
        the engine's own step 0 and helpers serve unchanged. Its tables are the ones a bridge
        pairs with (or, without a bridge, the distinct listed ones); it never steps them."""
        distinct = {t.table_id: t for t in self.sources}
        tables = (
            self.bridge_tables
            if self.bridged or not distinct  # the previous map alone: the tables it may hold
            else sorted(distinct.values(), key=lambda t: (t.date, t.suffix))
        )
        return ChainConfig(
            self.name,
            list(tables),
            self.options,
            self.seed,
            first_map=self.previous,
            sera_policy=self.sera_policy,
            seed_chart=self.previous_chart,
        )


def _options(path: Path, raw: dict[str, Any], relax: str) -> tuple[MapOptions, int]:
    """[options]: `starts` (required) and any MapOptions key but the chain-only ones."""
    data = dict(raw)
    refused = [k for k in REFUSED_OPTIONS if k in data]
    if refused:
        raise ChainConfigError(
            f"{path}: [options] {', '.join(refused)} are a chain's; a round merge has one relax,"
            " sized by `starts`"
        )
    if "starts" not in data:
        raise ChainConfigError(f"{path}: [options] must state starts (the relax's map count)")
    starts = data.pop("starts")
    if isinstance(starts, bool) or not isinstance(starts, int) or starts < 1:
        raise ChainConfigError(f"{path}: [options] starts must be a whole number above 0")
    options = parse_config(data, MapOptions, base_dir=path.resolve().parent, source=path)
    scratch, incremental = (starts, 0) if relax == "scratch" else (0, starts)
    return dataclasses.replace(
        options, scratch_starts=scratch, incremental_starts=incremental
    ), starts


def load_round_config(
    path: Path, inputs_dir: Path, tables_store: Path, dataset: str | None = None
) -> RoundMergeConfig:
    """Read and resolve a round file, so that what can be found before any relax is found here:
    an unknown shape, a previous map the shape does not take (or lacks), a listed id the store
    does not have (all of them named, design rule 1), a source count that is not the expected one.

    `dataset` is the variant's own `<lab>/<group>/<variant>` (from the file's path): `[tables]
    dataset` must be its `<lab>/<group>`, one fact spelled twice."""
    from af.chain.tables import tables_from_store

    path = Path(path)
    _require_explicit(path)  # minimum_column_basis stated, no renamed option
    s = load_config(path, RoundSettings)
    if s.shape not in SHAPES:
        raise ChainConfigError(f"{path}: shape must be one of {sorted(SHAPES)}: {s.shape!r}")
    shape = SHAPES[s.shape]
    if shape.previous and s.previous is None:
        raise ChainConfigError(f"{path}: shape {s.shape!r} needs `previous`, the previous map")
    if not shape.previous and (s.previous is not None or s.previous_chart is not None):
        raise ChainConfigError(f"{path}: shape {s.shape!r} takes no previous map")
    if shape.previous and s.previous_chart is None:
        raise ChainConfigError(
            f"{path}: `previous` needs [previous_chart] (bridge = true or false, stated)"
        )
    if s.previous_chart is not None and s.previous_chart.af_only_tables != "leave-out":
        raise ChainConfigError(
            f"{path}: [previous_chart] af_only_tables is a chain's (a round merge steps nothing)"
        )
    sel = s.select
    if sel.drop_cell or sel.sequence_rules:
        raise ChainConfigError(
            f"{path}: [select] in a round merge takes the ferret-only policy and"
            " [[select.remove]] only; drop_cell and by_sequence are a chain's"
        )
    if dataset is not None and s.tables.dataset != dataset.rsplit("/", 1)[0]:
        raise ChainConfigError(
            f"{path}: [tables] dataset {s.tables.dataset!r} is not this variant's"
            f" {dataset.rsplit('/', 1)[0]!r} (from its path)"
        )
    if not s.tables.sources and s.shape != "previous-simple":
        raise ChainConfigError(
            f"{path}: [tables] sources lists no table (only a previous-simple round, which maps"
            " the previous map again, may list none)"
        )
    options, starts = _options(path, s.options, shape.relax)

    tables_source: dict[str, str] | None
    if s.tables.directory is not None:
        group = s.tables.dataset.rsplit("/", 1)[-1]
        tables = tables_from_directory(s.tables.directory, group)
        tables_source, where = None, str(s.tables.directory)
    else:
        ref, tables = tables_from_store(tables_store, s.tables.dataset, inputs_dir, set())
        tables_source, where = ref.to_json(), f"{s.tables.dataset} ({ref.version})"
    by_id = {t.table_id: t for t in tables}
    missing = [tid for tid in dict.fromkeys(s.tables.sources) if tid not in by_id]
    if missing:
        raise ChainConfigError(
            f"{path}: {len(missing)} of {len(set(s.tables.sources))} listed table ids are not in"
            f" {where}: {', '.join(missing)}"
        )
    sources = [by_id[tid] for tid in s.tables.sources]

    previous_sources, bridge_tables = 0, []
    previous_undated: str | None = None
    if s.previous is not None:
        assert s.previous_chart is not None
        if not s.previous.is_file():
            raise ChainConfigError(f"{path}: previous map missing: {s.previous}")
    if s.previous is not None and not sources:
        if s.previous_chart is not None and s.previous_chart.bridge:
            raise ChainConfigError(
                f"{path}: a round that lists no table maps the previous map alone: nothing to"
                " bridge (bridge = false)"
            )
        held = _named_dates(read_chart(s.previous))
        previous_sources = len(chart_sources(read_chart(s.previous)))
        bridge_tables = [t for t in tables if t.date in held]
        if not bridge_tables:
            raise ChainConfigError(
                f"{path}: no table is listed and none of {where}'s tables is dated as a source of"
                " the previous map: nothing ties the map to the dataset it is published under"
            )
    elif s.previous is not None:
        assert s.previous_chart is not None  # refused above when the shape takes a previous map
        previous_chart = read_chart(s.previous)
        try:
            dates = bridge.seed_layer_dates(
                previous_chart, s.previous, s.previous_chart.source_dates_from
            ).dates
        except bridge.BridgeError as e:
            # Q645: without a bridge nothing pairs a table with a layer, so the previous map is
            # taken by its source list, as a previous-simple round and the acceptance take it.
            # A bridged round, or one that names `source_dates_from`, still needs a date per layer.
            if s.previous_chart.bridge or s.previous_chart.source_dates_from is not None:
                raise ChainConfigError(f"{path}: the previous map's sources: {e}") from None
            previous_undated = str(e)
            previous_sources = len(chart_sources(previous_chart))
            held = _named_dates(previous_chart)
            bridge_tables = [t for t in tables if t.date in held]
        else:
            previous_sources = len(dates)
            bridge_tables = [t for t in tables if t.date >= min(dates)]
            if s.previous_chart.bridge and not bridge.seed_split(dates, bridge_tables).in_seed:
                raise ChainConfigError(
                    f"{path}: the previous map shares no table with {s.tables.dataset}: nothing"
                    " to bridge its identities through"
                )
    total = previous_sources + len(sources)
    if total != s.acceptance.expected_sources:
        raise ChainConfigError(
            f"{path}: [acceptance] expected_sources = {s.acceptance.expected_sources}, but the"
            f" merge would have {total} ({previous_sources} from the previous map +"
            f" {len(sources)} listed)"
        )
    cfg = RoundMergeConfig(
        name=s.name,
        seed=s.seed,
        shape=s.shape,
        sources=sources,
        options=options,
        starts=starts,
        expected_sources=s.acceptance.expected_sources,
        tables_source=tables_source,
        dataset=s.tables.dataset,
        sera_policy=_sera_policy(path, s.select),
        previous=s.previous,
        previous_chart=s.previous_chart,
        previous_sources=previous_sources,
        previous_undated=previous_undated,
        remove=list(sel.remove),
        bridge_tables=bridge_tables,
        tables_directory=s.tables.directory,
        column_basis_adjustments=list(s.adjust_column_bases),
    )
    if s.titres.overrides is not None:
        cfg.titre_overrides = _load_overrides(path, cfg, s.titres.overrides)
    _check_rules_match(path, cfg)
    return cfg


def _load_overrides(
    path: Path, cfg: RoundMergeConfig, overrides: Path
) -> titre_overrides.OverrideSet:
    """The rows for this round's table group, each checked against the listed tables as the merge
    step will see them (after the ferret-only policy): a row that finds its serum in none of them
    is refused here, before any relax is paid for. Read once per distinct table."""
    try:
        found = titre_overrides.load(overrides, cfg.dataset.rsplit("/", 1)[-1])
        reports = [
            titre_overrides.apply(found.rows, select.apply_sera_policy(cfg.sera_policy, c)[0])[1]
            for c in (read_chart(p) for p in dict.fromkeys(t.path for t in cfg.sources))
        ]
        titre_overrides.check_matches(
            found.rows, titre_overrides.total(reports, found.rows), str(path)
        )
    except titre_overrides.OverrideError as e:
        raise ChainConfigError(f"{path}: {e}") from None
    return found


def _named_dates(chart: Chart) -> set[datetime.date]:
    """The dates a chart's sources name, where they name one (an older pipeline's first source,
    the map it merged onto, names none)."""
    out = set()
    for s in chart_sources(chart):
        digits = re.sub(r"\D", "", str(s.get("D", "")))[:8]
        try:
            out.add(datetime.datetime.strptime(digits, "%Y%m%d").date())
        except ValueError:
            continue
    return out


def _check_rules_match(path: Path, cfg: RoundMergeConfig) -> None:
    """Design rule 1 for a round merge: every rule removes something from the merged chart, so
    from at least one source. Checked on the sources as the merge step sees them: the previous map
    as step 0 makes it (bridged to the store's identities when [previous_chart] bridge = true) and
    each distinct table after the ferret-only policy. Read once per distinct table: a repeat holds
    the same points. A rule matching only a spelling the bridge converts, or only a serum the
    policy removes, is refused here, not after the merge."""
    if not cfg.remove:
        return
    left = list(cfg.remove)
    for chart in _sources_as_merged(path, cfg):
        left = [r for r in left if not select.removed_by([r], chart)[0]["points"]]
        if not left:
            return
    raise ChainConfigError(
        f"{path}: select.remove rule(s) match nothing in any source of the round (the previous"
        " map as step 0 makes it, and every listed table after the ferret-only policy): "
        + "; ".join(str(r.to_json()) for r in left)
    )


def _sources_as_merged(path: Path, cfg: RoundMergeConfig) -> Iterator[Chart]:
    """The previous map and each distinct listed table, as `_round_merge_step` receives them."""
    if cfg.previous is not None:
        previous = read_chart(cfg.previous)
        # step 0's conversion (engine._bridged_first_step); its layout does not matter here
        if cfg.bridged:
            assert cfg.previous_chart is not None
            try:
                previous = bridge.bridge_seed(
                    previous, seed_split(cfg.engine_view()), cfg.previous_chart.drop_serum_id_prefix
                ).chart
            except bridge.BridgeError as e:
                raise ChainConfigError(f"{path}: bridging the previous map: {e}") from None
        yield previous
    for p in dict.fromkeys(t.path for t in cfg.sources):
        yield select.apply_sera_policy(cfg.sera_policy, read_chart(p))[0]


def config_to_json(cfg: RoundMergeConfig) -> dict[str, Any]:
    """The round as chain.json's `config`: the keys a chain's review page and publish read
    (name, options, tables, tables_source, first_map), plus the round's own."""
    shape = cfg.kind
    return {
        "name": cfg.name,
        "seed": cfg.seed,
        "shape": cfg.shape,
        "merge": shape.merge.value,
        "relax": shape.relax,
        "starts": cfg.starts,
        "expected_sources": cfg.expected_sources,
        # publish records it as an input, as it does a chain's seed
        "first_map": None if cfg.previous is None else str(cfg.previous),
        **({"previous_chart": cfg.previous_chart.to_json()} if cfg.previous_chart else {}),
        # only a round whose previous map cannot be dated layer by layer has the key (Q645)
        **({"previous_undated": cfg.previous_undated} if cfg.previous_undated else {}),
        # The previous map, named for a reader of this record. The seed step DOES bake that
        # map's transformation into the coordinates (module docstring, Q428 a); af.map does not
        # read this key, and orients a figure to the previous round instead.
        "orientation_reference": None if cfg.previous is None else str(cfg.previous),
        "tables_source": cfg.tables_source,
        # only a round read from a directory has the key, so the others' records are unchanged
        **({"tables_directory": str(cfg.tables_directory)} if cfg.tables_directory else {}),
        "selection": {
            "dataset": cfg.dataset,
            "sources": [t.table_id for t in cfg.sources],
        },
        "options": option_parameters(cfg.options),
        "non_ferret_sera": cfg.sera_policy.to_json(),
        **({"select_remove": [r.to_json() for r in cfg.remove]} if cfg.remove else {}),
        **(
            {"column_basis_adjustments": [a.to_json() for a in cfg.column_basis_adjustments]}
            if cfg.column_basis_adjustments
            else {}
        ),
        **({"titre_overrides": cfg.titre_overrides.to_json()} if cfg.titre_overrides else {}),
        "tables": [
            {
                "position": k,
                "table_id": t.table_id,
                "path": str(t.path),
                "date": t.date.isoformat(),
                "suffix": t.suffix,
                "warnings": list(t.warnings),
                **({"repeat_drops": list(t.repeat_drops)} if t.repeat_drops else {}),
                **({"distinct_marked": list(t.distinct_marked)} if t.distinct_marked else {}),
            }
            for k, t in enumerate(cfg.sources)
        ],
    }


# ----------------------------------------------------------------------
# acceptance


def chart_sources(chart: Chart) -> list[dict[str, Any]]:
    """A chart's source list as a merge builds it: its `S`, or the chart itself for one table."""
    return [{k: v for k, v in s.items() if k != "S"} for s in (chart.info.get("S") or [chart.info])]


def acceptance(
    merged: Chart, previous: Chart | None, tables: list[Chart], ids: list[str], expected: int
) -> dict[str, Any]:
    """Whether the merged chart's sources are the previous map's followed by each listed table's,
    in order, `expected` in all, and its layers the previous map's own followed by each table's.
    A previous map's source count need not be its layer count: an older pipeline's incremental
    merge keeps the map it merged onto as one source holding all of that map's layers. Every
    mismatch is listed, not just the first."""
    want = (chart_sources(previous) if previous is not None else []) + [
        s for t in tables for s in chart_sources(t)
    ]
    got = chart_sources(merged)
    layers = len(chart_layers(merged))
    first = len(want) - len(ids)
    labels = ["previous"] * first + ids
    wrong = [
        {"position": k, "source": labels[k] if k < len(labels) else None,
         "expected": want[k] if k < len(want) else None, "merged": got[k] if k < len(got) else None}
        for k in range(max(len(want), len(got)))
        if k >= len(want) or k >= len(got) or want[k] != got[k]
    ]  # fmt: skip
    problems = [f"{len(wrong)} source(s) differ from the configured list"] if wrong else []
    if len(got) != expected:
        problems.append(f"{len(got)} sources, expected {expected}")
    want_layers = sum(
        len(chart_layers(c)) for c in ([previous] if previous is not None else []) + tables
    )
    if layers != want_layers:
        problems.append(
            f"{layers} titre layers, expected {want_layers} (the previous map's and each table's)"
        )
    return {
        "passed": not problems,
        "expected_sources": expected,
        "sources": len(got),
        "layers": layers,
        "previous_sources": first,
        "listed": len(ids),
        "repeats": {tid: n for tid, n in Counter(ids).items() if n > 1},
        "problems": problems,
        "differing": wrong,
    }


# ----------------------------------------------------------------------
# steps


def _merge_options(cfg: RoundMergeConfig) -> MergeOptions:
    o = cfg.options
    return MergeOptions(
        merge_type=MergeType.SIMPLE,  # merge_many; an incremental shape adds the layout after
        combine_copied_references=o.combine_copied_references,
        titres=MergeSettings(sd_limit=o.sd_limit),
        column_bases=ColumnBasisConvention(o.column_bases),
    )


def _merge_record(merged: Chart, report: MergeReport | None, labels: list[str]) -> dict:
    """The merge's counts, and what each merged source did to the points (merge_many's steps:
    one per source after the first)."""
    out: dict[str, Any] = {
        "antigens": merged.n_antigens,
        "sera": merged.n_sera,
        "layers": len(chart_layers(merged)),
    }
    if report is not None:
        out["outcomes"] = {str(k): int(v) for k, v in sorted(report.outcomes.items())}
        out["steps"] = [
            {"source": label, **step.to_dict()}
            for label, step in zip(labels[1:], report.steps, strict=True)
        ]
    return out


def _round_merge_step(
    cfg: RoundMergeConfig,
    directory: Path,
    runner: Runner,
    *,
    index: int,
    mapper: Mapper,
    previous_path: Path | None,
) -> None:
    """Merge the previous map (if any) and every listed table at once, check the sources, relax."""
    o, shape, view = cfg.options, cfg.kind, cfg.engine_view()
    previous = read_chart(previous_path) if previous_path is not None else None
    tables, sera, edits = [], {}, []
    for t in cfg.sources:  # each occurrence read and filtered alike: repeats merge as listed
        table, sera[t.table_id] = select.apply_sera_policy(cfg.sera_policy, read_chart(t.path))
        if cfg.titre_overrides is not None:  # the hand edits, in the layer they belong to
            table, edit = titre_overrides.apply(cfg.titre_overrides.rows, table)
            edits.append(edit)
        tables.append(table)
    override_record = _override_record(cfg, edits)
    charts = ([previous] if previous is not None else []) + tables
    labels = (["previous"] if previous is not None else []) + [t.table_id for t in cfg.sources]
    report: MergeReport | None = None
    if len(charts) == 1:  # a copy: the previous map alone keeps its own projections
        merged = dataclasses.replace(charts[0], projections=[])
    else:
        merged, report = merge_many(charts, _merge_options(cfg))
    merged.projections = []
    if shape.merge == MergeType.INCREMENTAL:
        assert previous is not None and cfg.previous_chart is not None
        # on the whole merge, which keeps the previous map's points first and in order; a rule
        # below then takes each removed point's row out with it (Chart.select)
        merged.projections = [
            incremental_projection(previous, merged, cfg.previous_chart.projection)
        ]
    write_chart(merged, directory / "merge.ace")
    ids = [t.table_id for t in cfg.sources]
    accepted = acceptance(merged, previous, tables, ids, cfg.expected_sources)
    if not accepted["passed"]:
        (directory / "acceptance.json").write_text(json.dumps(accepted, indent=1, default=str))
        raise RoundMergeError(
            f"{cfg.name}: the merged sources are not the configured list:"
            f" {'; '.join(accepted['problems'])} (see {directory / 'acceptance.json'})"
        )
    whole = merged
    removed: list[dict] = []
    if cfg.remove:
        merged, removed = remove_points(
            cfg.name, cfg.remove, whole, list(zip(labels, charts, strict=True))
        )
        write_chart(merged, directory / "merge.ace")  # the chart the relax maps
    adjustments: list[dict] = []
    if cfg.column_basis_adjustments:  # merge.ace stays as merged (and selected), as merge_all's
        merged, adjustments = adjust.apply(cfg.column_basis_adjustments, merged)

    arrays = scratch_arrays(merged, o)
    inputs = ([previous_path] if previous_path is not None else []) + [t.path for t in cfg.sources]
    seed = _step_seed(view, index, inputs)
    start = None
    if shape.relax == "incremental":
        start = merged.projections[0].layout.copy()
        start[arrays["disconnected"]] = np.nan
    maps = mapper.make(
        runner,
        f"{cfg.name}/{index:04d}/{shape.relax}",
        arrays,
        cfg.starts,
        o.dimensions,
        seed,
        start,
        move_groups=o.move_groups,
        resolve_best=o.resolve_best,
        move_lower=o.move_lower,
        move_lower_rule=o.move_lower_rule,
    )
    chart = _map_chart(
        merged,
        _projections(distinct_basins(maps, o.projections_to_keep), arrays, o.minimum_column_basis),
    )
    write_chart(chart, directory / f"{shape.relax}.ace")
    shutil.copyfile(directory / f"{shape.relax}.ace", directory / CHOSEN)
    record: dict[str, Any] = {
        "index": index,
        # the last source merged: the previous map's file when it is the only one, as step 0
        "table_id": ids[-1] if ids else Path(str(cfg.previous)).name,
        "round_merge": {
            "shape": cfg.shape,
            "merge": shape.merge.value,
            "relax": shape.relax,
            "starts": cfg.starts,
        },
        "sources": [
            {"position": k, "table_id": t.table_id, "table_sha256": sha256_path(t.path)}
            for k, t in enumerate(cfg.sources)
        ],
        **(
            {
                "previous": {
                    "source": str(cfg.previous),
                    "seeded_from_sha256": sha256_path(previous_path),
                    "sources": cfg.previous_sources,
                    "projection": cfg.previous_chart.projection if cfg.previous_chart else 0,
                },
                "orientation_reference": str(cfg.previous),
            }
            if previous_path is not None
            else {}
        ),
        "optimiser": mapper.optimiser.name,
        "chosen": shape.relax,
        "stress": {shape.relax: maps[0]["stress"]},
        "start_stresses": {shape.relax: [r["stress"] for r in maps]},
        **_search(mapper.optimiser, {shape.relax: maps}),
        "trapped_loop": {shape.relax: _loop(maps)},
        "merge": _merge_record(whole, report, labels),
        **(
            {
                "removed": removed,
                "after_select": {"antigens": merged.n_antigens, "sera": merged.n_sera},
            }
            if cfg.remove
            else {}
        ),
        **({"column_basis_adjustments": adjustments} if adjustments else {}),
        **({"titre_overrides": override_record} if override_record else {}),
        "non_ferret_sera": sera,
        "acceptance": accepted,
    }
    diagnostics = step_diagnostics(
        chart, _previous_kept(cfg, previous), None, None, arrays, mapper.optimiser, view, report,
        merged=whole,  # the report's indices are the merge's, before [[select.remove]] (Q436 a)
    )  # fmt: skip
    # control_flags are the flags one step's own table newly completes; with every source merged
    # at once they would be the last table's read as the whole map's (as for merge_all)
    diagnostics.pop("control_flags", None)
    diagnostics.update(run_threads({shape.relax: _threads(maps)}))
    diagnostics.update(two_position_points(chart, maps))
    if o.move_groups:
        diagnostics["group_moves"] = group_moves(chart, _loop(maps).get("groups"))
    record["diagnostics"] = diagnostics
    _write_step_record(directory, record, mapper)


def _override_record(cfg: RoundMergeConfig, edits: list[list[dict]]) -> list[dict] | None:
    """What each override row did over the listed tables: the distinct sera it matched, the tables
    holding that serum and the titres it changed by condition. A row matching nothing is an error
    unless optional (load_round_config checked; this guards the merge itself)."""
    if cfg.titre_overrides is None:
        return None
    totals = titre_overrides.total(edits, cfg.titre_overrides.rows)
    try:
        titre_overrides.check_matches(cfg.titre_overrides.rows, totals, cfg.name)
    except titre_overrides.OverrideError as e:
        raise RoundMergeError(str(e)) from None
    return totals


def _previous_kept(cfg: RoundMergeConfig, previous: Chart | None) -> Chart | None:
    """The previous map as the diagnostics must see it: they pair its points with the map's by
    position (a merge keeps the previous points first and in order). A rule that removed some of
    them shifts the rest, so the diagnostics get the previous map's best layout with the same
    rules applied, which keeps the remaining points first and in order. Chart.select leaves that
    layout's stress unknown; it is recomputed on the points kept (af.chain.seed.seed_stress, the
    layout unchanged), so the stress-per-term change compares like with like."""
    if previous is None or not cfg.remove:
        return previous
    best = dataclasses.replace(previous, projections=[previous.best()])
    kept = select.apply(cfg.remove, best)[0]
    [projection] = kept.projections
    projection.stress = seed_stress(kept, projection)[0]
    return kept


def remove_points(
    name: str, rules: list[select.RemoveRule], merged: Chart, sources: list[tuple[str, Chart]]
) -> tuple[Chart, list[dict]]:
    """`merged` without the points the rules remove, as the older pipeline removed them: from the
    merged chart, previous map included. Per rule, the designations removed and, per source in
    merge order (repeats as listed), how many of them it holds. A rule removing nothing is an
    error (design rule 1; load_round_config checked the sources, this checks the merge)."""
    filtered, report = select.apply(rules, merged)
    empty = [r for r in report if not r["points"]]
    if empty:
        raise RoundMergeError(
            f"{name}: select.remove rule(s) remove nothing from the merged chart:"
            f" {'; '.join(str({k: v for k, v in r.items() if k != 'points'}) for r in empty)}"
        )
    for rule, r in zip(rules, report, strict=True):
        r["per_source"] = [
            {
                "position": k,
                "source": label,
                "points": len(select.removed_by([rule], c)[0]["points"]),
            }
            for k, (label, c) in enumerate(sources)
        ]
    return filtered, report


def _ace(path: Path) -> object:
    return read_json(path)


def _json(path: Path) -> object:
    return json.loads(path.read_text())


def _removes_sera(cfg: RoundMergeConfig) -> bool:
    """Whether the ferret-only policy takes any serum out of the listed tables. Only then is it a
    step parameter: its markers file's path would otherwise remake an unchanged round moved to
    another machine (engine._removes_sera, for the listed tables rather than a chain's)."""
    if cfg.sera_policy.mode != "exclude":
        return False
    markers = list(cfg.sera_policy.markers)
    distinct = {t.table_id: t.path for t in cfg.sources}
    return any(non_ferret(read_chart(p), markers).non_ferret for p in distinct.values())


def round_steps(cfg: RoundMergeConfig, root: Path, mapper: Mapper) -> list[Step]:
    """Step 0 is the previous map as a seeded chain's step 0 (when the shape has one); the last
    step merges and relaxes. Every source is an input of that step, repeats under their position."""
    view = cfg.engine_view()
    common: dict[str, Any] = {
        "round_merge": cfg.name,
        "shape": cfg.shape,
        "options": option_parameters(cfg.options),
        "starts": cfg.starts,
        "optimiser": mapper.optimiser.name,
        "seed": cfg.seed,
    }
    if _removes_sera(cfg):  # as a chain: the policy (its markers by content) keys a step only
        common["non_ferret_sera"] = cfg.sera_policy.key_json()  # when it removes a serum here
    if mapper.optimiser.numerics is not None:
        common["numerics"] = mapper.optimiser.numerics
    if cfg.options.move_lower:
        rule = mapper.optimiser.move_lower_rule(cfg.options.move_lower_rule)
        if rule is None:
            raise ChainConfigError(f"{cfg.name}: move_lower needs an optimiser with the rule")
        common["move_lower_rule"] = rule
    if cfg.previous_chart is not None:
        common["previous_chart"] = cfg.previous_chart.key_json()  # by content, not path (Q694)
    steps: list[Step] = []
    previous_chosen: Path | None = None
    if cfg.previous_only:  # no step 0 (module docstring): the one step reads the previous map
        previous_chosen = cfg.previous
    elif cfg.previous is not None:
        d0 = step_dir(root, 0)
        # which store tables the previous map holds: the engine's own split, as for a chain
        split = seed_split(view) if cfg.bridged else None
        outputs = [d0 / CHOSEN, d0 / STEP_RECORD] + ([d0 / BRIDGE_RECORD] if split else [])
        inputs = {"source": cfg.previous}
        if split is not None:  # the converted map follows the shared tables' content too
            inputs |= {f"bridge {t.table_id}": t.path for t, _ in split.in_seed}
        steps.append(
            Step(
                name="step-0000",
                action=_action(
                    functools.partial(
                        _first_step, view, mapper=mapper, split=split, undated=cfg.previous_undated
                    ),
                    d0,
                ),
                inputs=inputs,
                outputs=[Artefact(p, parse=_ace if p.suffix == ".ace" else _json) for p in outputs],
                parameters={
                    **common,
                    "index": 0,
                    "source": cfg.previous.name,
                    # keys step 0 only when set, so a round whose layers are dated keeps its steps
                    **({"previous_undated": cfg.previous_undated} if cfg.previous_undated else {}),
                },
            )
        )
        previous_chosen = d0 / CHOSEN
    index = len(steps)
    d = step_dir(root, index)
    inputs = {"previous": previous_chosen} if previous_chosen is not None else {}
    inputs |= {f"source-{k:04d}": t.path for k, t in enumerate(cfg.sources)}
    outputs = [d / n for n in ("merge.ace", f"{cfg.kind.relax}.ace", CHOSEN)]
    steps.append(
        Step(
            name=f"step-{index:04d}",
            action=_action(
                functools.partial(
                    _round_merge_step,
                    cfg,
                    index=index,
                    mapper=mapper,
                    previous_path=previous_chosen,
                ),
                d,
            ),
            inputs=inputs,
            outputs=[Artefact(p, parse=_ace) for p in outputs]
            + [Artefact(d / STEP_RECORD, parse=_json)],
            parameters={
                **common,
                "index": index,
                "sources": [t.table_id for t in cfg.sources],
                "expected_sources": cfg.expected_sources,
                # the merge step's alone (step 0 is the previous map, untouched by the rules),
                # and only when there are rules, so a round without them keeps its steps
                **({"select_remove": [r.to_json() for r in cfg.remove]} if cfg.remove else {}),
                # the rows, not the file's path: a moved file, same decisions, remakes nothing
                **(
                    {"titre_overrides": cfg.titre_overrides.step_parameters()}
                    if cfg.titre_overrides
                    else {}
                ),
                **(
                    {
                        "column_basis_adjustments": [
                            a.to_json() for a in cfg.column_basis_adjustments
                        ]
                    }
                    if cfg.column_basis_adjustments
                    else {}
                ),
            },
        )
    )
    return steps


def run_round_merge(
    cfg: RoundMergeConfig,
    root: Path,
    optimiser: Optimiser | None = None,
    runner: Runner | None = None,
    split: SplitStarts | None = None,
    site: str | None = None,
) -> list[StepResult]:
    """Run or resume the round merge in `root` (af.store.Work: <work>/chains/<dataset>) and write
    its chain.json; returns every step, skipped or remade."""
    optimiser = optimiser or default_optimiser()
    root = Path(root)
    steps = round_steps(cfg, root, Mapper(optimiser, split, site))
    pipeline = Pipeline(steps, state_dir=root / "state", runner=runner or LocalRunner(), root=root)
    outcomes = pipeline.run()
    results = [
        StepResult(
            i,
            step_dir(root, i),
            o.status == "skipped",
            json.loads((step_dir(root, i) / STEP_RECORD).read_text()),
        )
        for i, o in enumerate(outcomes)
    ]
    _write_record(root, cfg, results, optimiser, n_steps=len(steps))
    return results


def _write_record(
    root: Path, cfg: RoundMergeConfig, results: list[StepResult], optimiser: Optimiser, n_steps: int
) -> None:
    """chain.json, in the chain's layout (so the review page and publish read it) with the round's
    mode, shape and acceptance at the top."""
    last = results[-1].record if results else {}
    doc: dict[str, Any] = {
        "mode": MODE,
        "config": config_to_json(cfg),
        "optimiser": optimiser.name,
        **({"numerics": optimiser.numerics} if optimiser.numerics is not None else {}),
        # how many rough incremental starts the optimiser refines fine; the scratch arm's count is
        # options.scratch_refine, in the config
        **({"refine_best": optimiser.refine_best} if optimiser.refine_best is not None else {}),
        "complete": len(results) == n_steps,
        "acceptance": last.get("acceptance"),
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
        "non_ferret_sera": _sera_summary(cfg.engine_view(), results, root),
        "stale_step_directories": sorted(
            p.name
            for p in (root / "steps").iterdir()
            if p.is_dir() and not p.name.startswith(".") and int(p.name) >= n_steps
        ),
    }
    write_json_atomic(root / CHAIN_RECORD, doc, indent=1)


# ----------------------------------------------------------------------
# command line


def main(argv: list[str]) -> int:
    from af.chain.__main__ import RunSettings, _optimiser, dataset_from_path
    from af.chain.publish import publish_chain
    from af.chain.review import build_review
    from af.pipeline.config import make_runner
    from af.run.runtime import release_info, require_python
    from af.store import Store
    from af.store.work import Work
    from af.util.launch import launch_record

    parser = argparse.ArgumentParser(
        prog="python -m af.chain.roundmerge", description=__doc__.split("\n")[0]
    )
    parser.add_argument("round", type=Path, help="round merge config (TOML)")
    parser.add_argument("run", type=Path, help="run config (TOML), as for python -m af.chain")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    dataset = dataset_from_path(args.round)
    run = load_config(args.run, RunSettings)
    if run.python is not None:
        require_python(run.python)
    release = release_info()
    log.info(
        "%s: af %s", dataset, release["commit"] if release else f"not a release ({sys.executable})"
    )
    work = Work.open(run.paths.work).dataset("chains", dataset)
    started_on = Store.open(run.paths.store).head("chains", dataset)  # publish onto it only (Q713)
    cfg = load_round_config(
        args.round, inputs_dir=work.root / "inputs", tables_store=run.paths.store, dataset=dataset
    )
    split = SplitStarts(run.split.chunks, work.tmp, run.split.threads) if run.split else None
    results = run_round_merge(
        cfg,
        work.root,
        optimiser=_optimiser(run),
        runner=make_runner(run.runner, args.run, default_work_dir=work.root / "jobs"),
        split=split,
        site=run.site,
    )
    log.info(
        "%s: %s, %d source(s) + %d from the previous map; acceptance passed; %d step(s) remade",
        dataset,
        cfg.shape,
        len(cfg.sources),
        cfg.previous_sources,
        sum(1 for r in results if not r.reused),
    )
    log.info("review page: %s", build_review(work.root))
    if run.publish:
        log.info(
            "published %s",
            publish_chain(
                run.paths.store,
                dataset,
                work.root,
                launch=launch_record("af.chain.roundmerge", args.run),
                parent=started_on,
            ),
        )
    return 0


if __name__ == "__main__":
    from af.run.job import run_main

    run_main(lambda: main(sys.argv[1:]))  # Ctrl-C / SIGTERM stop it at once
