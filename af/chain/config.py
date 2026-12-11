"""Chain configuration: which tables, in what order, and how each step is mapped.

A chain is data, not code (today's chains are Python files that glob a directory). The
config is TOML read through `af.util.config`; the table list is resolved once into
(table id, path, date, suffix) and the pipeline hashes each table when it runs, which is
what makes restart-from-change work.

Example::

    name = "labx-h9-hi"
    seed = 1

    [tables]                      # read from the run config's [paths] store
    dataset = "labx/h9-hi-turkey-labx"
    date_from = "2020-04-21"
    exclude = []

    [options]
    scratch_starts = 1000
    incremental_starts = 1000

    [[select.remove]]             # optional, repeatable: points left out (af.chain.select)
    what = "antigens"
    passage = "egg"
    reason = "egg-free map"
"""

from __future__ import annotations

import datetime
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from af.chain.adjust import ColumnBasisAdjustment
from af.chain.append import ORDERS, Order, Rerun, SettingsRerun
from af.chain.backend import DEFAULT_MOVE_LOWER_RULE, MOVE_LOWER_RULES
from af.chain.seed import STRESS_TOLERANCE
from af.chain.select import ROUND_ONLY_PASSAGES, DropCell, RemoveRule, Selection, SeraPolicy
from af.chain.sequence_select import SequenceRemovals
from af.chart.merge import ColumnBasisConvention
from af.chart.sera import read_markers
from af.util.artefacts import sha256_path
from af.util.config import load_config

CHOSEN_PROVENANCE = "chosen.ace.provenance.json"  # a step's build record (af.chain.engine CHOSEN)


class ChainConfigError(ValueError):
    pass


STEP_CHOICES = ("lower-stress", "incremental")
AF_ONLY_TABLES = ("leave-out", "append")


@dataclass(frozen=True)
class MapOptions:
    """How every step's maps are made. A pipeline parameter: changing it remaps every step."""

    dimensions: int = 2
    minimum_column_basis: str = "none"
    scratch_starts: int = 1000
    incremental_starts: int = 1000
    projections_to_keep: int = 10  # distinct basins kept per map (Procrustes RMSD > 0.5)
    disconnect_threshold: int | None = 3  # fewer REGULAR titres than this -> disconnected
    # A table whose reference block repeats an earlier table's titres exactly merges only its
    # test antigens (ae's "cheating assay"; renamed by Sarah, 6 Oct 2026).
    combine_copied_references: bool = True
    column_bases: str = ColumnBasisConvention.ADJUST_TO_NEXT.value
    sd_limit: float = 1.0
    grid_test: bool = True
    code_version: int = 1  # bump to force every step to be remade after a code change
    # Group-aware trap pass after the trapped-point loop (af.map.optimise.resolve_trapped;
    # Sarah, Q61, 26 Sep 2026). Moves points stuck together in a worse place; changes maps.
    move_groups: bool = False
    # One step instead of a chain: merge every selected table in order (simple merge, no layout
    # carried), then map the result from scratch. The round's own download_full does this (ae:
    # merge_type "simple", 10,000 optimisations); Sarah, 1 Oct 2026: all 18 maps from scratch
    # until chains' composition and selection issues are settled. Set scratch_starts with it.
    merge_all: bool = False
    # How a map from scratch is relaxed. "rough": every start rough, then the best
    # `scratch_refine` fine; 2.8x cheaper per start on a 7,094-point H1 merge with the same best
    # (06-optimiser). "fine": every start fine, af's method before 2 Oct 2026. Sarah, 2 Oct 2026:
    # "Yes, match AD".
    scratch_precision: str = "rough"
    # With scratch_precision = "rough": how many of the best rough scratch starts are minimised
    # again at fine precision (1 to 5). AD's chart-relax-grid refines ONE (every start rough, then
    # projection 0 fine: acmacs-chart-2 cc/chart-relax-grid.cc); af refined 5 from 2 Oct (Q336 a,
    # declared). Sarah, Q458, 6 Dec 2026: "5 starts was an intentional change, but maybe
    # unnecessary, leave it as option but make the chains going forward have a single". The
    # default stays 5, the value every chain before it was made with, so nothing published moves;
    # each new chain config says scratch_refine = 1. A search setting: the problem is unchanged.
    # (Incremental maps refine their best 5 as ae relax_incremental does: INCREMENTAL_REFINED.)
    scratch_refine: int = 5
    # How many of a map's best refined layouts the trapped-point loop resolves; the lowest is
    # kept. 1 (the default) resolves only the best, as every chain before 12 Oct 2026. A layout
    # that refines worse can resolve far lower (06-optimiser, gp-cnic: the best refined layout
    # resolved to 26,882, the next four to ~26,236). A search setting: the problem is unchanged.
    # At most 5, the layouts that are refined fine. Opt-in; using it is Sarah's decision (Q155).
    resolve_best: int = 1
    # The trapped-point loop's move-lower rule (af.map.optimise.MOVE_LOWER_RULE): after the loop,
    # move every point whose other position is lower, jointly, while the stress falls. The loop
    # alone leaves hemisphering points that each gain little but together gain more (06, Q195,
    # 14 Oct 2026). A search setting: the problem is unchanged. Opt-in; using it is Q195, Sarah's.
    move_lower: bool = False
    # Which move-lower rule, by the name it records (af.chain.backend.MOVE_LOWER_RULES):
    # "move-lower-1" (rounds until nothing is lower, at most 20) or "ad-last-round-1", AD's one
    # joint round after every map's trapped-point loop (Sarah, Q198 a, 16 Oct 2026: the chains
    # move to it once reports A and B are final). Only with move_lower. A search setting. With
    # resolve_best > 1 it runs on each of the best maps and the lowest is kept; AD ran it on
    # projection 0 only, which is resolve_best = 1, the default.
    move_lower_rule: str = DEFAULT_MOVE_LOWER_RULE
    # Which of a step's two maps is carried forward: "lower-stress", the lower of incremental and
    # scratch with ties to incremental (ae's rule, chains.py:choose_between_incremental_scratch),
    # or "incremental", always the map from the previous layout (continuity by rule). Q269 a
    # (Sarah, 24 Oct 2026) keeps ae's rule, so "lower-stress" stands and each step records which
    # of the two won.
    step_choice: str = "lower-stress"

    def __post_init__(self) -> None:
        ColumnBasisConvention(self.column_bases)  # raises on an unknown convention
        if self.step_choice not in STEP_CHOICES:
            raise ChainConfigError(
                f"step_choice must be one of {STEP_CHOICES}: {self.step_choice!r}"
            )
        if self.scratch_precision not in ("rough", "fine"):
            raise ChainConfigError(
                f"scratch_precision must be rough or fine: {self.scratch_precision!r}"
            )
        if not 1 <= self.resolve_best <= 5:
            raise ChainConfigError(f"resolve_best must be 1 to 5: {self.resolve_best!r}")
        if not 1 <= self.scratch_refine <= 5:
            raise ChainConfigError(f"scratch_refine must be 1 to 5: {self.scratch_refine!r}")
        refine_unchanged = self.scratch_refine == LATER_OPTIONS["scratch_refine"]
        if self.scratch_precision == "fine" and not refine_unchanged:
            # every start is fine already: the count would change no map, yet enter the step
            # parameters (rerunning steps) and read as a search difference that searched nothing
            raise ChainConfigError(
                f'scratch_refine = {self.scratch_refine} needs scratch_precision = "rough":'
                " with every start fine there is nothing to refine"
            )
        if self.scratch_precision == "rough" and self.resolve_best > self.scratch_refine:
            # the trapped-point loop would run on rough layouts the refine stage never finished,
            # and a rough layout's stress is not comparable with a refined one's
            raise ChainConfigError(
                f"resolve_best = {self.resolve_best} needs scratch_refine >= it: the scratch arm"
                f" refines only its best {self.scratch_refine}, so the rest are rough layouts"
            )
        if self.move_lower_rule not in MOVE_LOWER_RULES:
            raise ChainConfigError(
                f"move_lower_rule must be one of {sorted(MOVE_LOWER_RULES)}:"
                f" {self.move_lower_rule!r}"
            )
        if self.move_lower_rule != DEFAULT_MOVE_LOWER_RULE and not self.move_lower:
            raise ChainConfigError(
                f"move_lower_rule = {self.move_lower_rule!r} needs move_lower = true: alone it"
                " would change nothing"
            )


# Options added after chains were first published, with the value that reproduces them. They
# enter a step's parameters (and chain.json) only when set otherwise, so adding one neither
# reruns nor republishes existing chains.
LATER_OPTIONS = {
    "move_groups": False,
    "merge_all": False,
    "scratch_precision": "fine",
    "resolve_best": 1,
    "scratch_refine": 5,
    "move_lower": False,
    "move_lower_rule": DEFAULT_MOVE_LOWER_RULE,
    "step_choice": "lower-stress",
}


# Options renamed after chains were published: they enter a step's parameters (and chain.json)
# under the name they were published with, in the same place, so a rename reruns nothing.
PUBLISHED_NAMES = {"combine_copied_references": "combine_cheating_assays"}


def option_parameters(options: MapOptions) -> dict[str, Any]:
    params = asdict(options)
    for name, old in LATER_OPTIONS.items():
        if params[name] == old:
            del params[name]
    return {PUBLISHED_NAMES.get(k, k): v for k, v in params.items()}


@dataclass(frozen=True)
class TableSelection:
    """Either a tables-store dataset (`dataset`, the normal case) or a directory of `.ace`
    tables (`directory` + `group`, for comparisons with ae-era tables).

    The tables store is not named here: where it lives is a fact about the machine, so it
    comes from the run config (`[paths] store`) and one chain file runs anywhere. `store` is
    still parsed only so that a chain file that sets it is refused with a clear message.
    """

    store: Path | None = None  # refused: see load_chain_config
    dataset: str | None = None  # e.g. "labx/h3-hi-turkey-labx"
    directory: Path | None = None
    group: str | None = None
    date_from: str | None = None  # ISO date, inclusive
    date_to: str | None = None
    exclude: list[str] = field(default_factory=list)  # table ids; each must match a table
    # "date" (every table in test-date order) or "append-to-published": the published chain's
    # order kept and new tables appended, late ones recorded (af.chain.append; Q164, Q224)
    order: str = "date"
    rerun_from: list[Rerun] = field(default_factory=list)  # revised or dropped tables, decided
    rerun_settings: list[SettingsRerun] = field(default_factory=list)  # changed parameters, decided

    def __post_init__(self) -> None:
        if self.order not in ORDERS:
            raise ChainConfigError(f"[tables] order must be one of {ORDERS}: {self.order!r}")
        # rerun_from goes with either order: a date-order chain continuing its published version
        # also stops before remaking published steps (af.chain.carry, Sarah 8 Dec 2026)
        if self.rerun_settings and self.order != "append-to-published":
            raise ChainConfigError(
                '[tables] rerun_settings goes with order = "append-to-published"'
            )


@dataclass(frozen=True)
class Reference:
    """A reference map of the same data to measure the finished map against (af.chain.reference):
    `chart` is relative to the run config's `references` directory (where reference maps live
    is a fact about the machine). Measurement only: nothing from it enters the map. A chain may
    name several (`[[reference]]`), e.g. a round's unadjusted output and its adjusted map: Sarah,
    2 Oct 2026, "Can not expect af to find the result of an adjustment"."""

    label: str  # how the review and the provenance name it, e.g. "downloaded.ace (the ae round)"
    chart: str
    starts: int = 50  # seeded relaxations for the basin measurement


@dataclass(frozen=True)
class SeedChart:
    """How a chain uses its seed chart (`first_map`) when the seed was made elsewhere, e.g. the
    map as shipped for a report (`[seed_chart]` in the chain file; af.chain.bridge).

    `bridge`: convert the seed's point identities to the tables store's through the tables both
    hold, and step only through the tables after the seed. `drop_serum_id_prefix`: a lab code
    the store writes in front of serum ids and the seed may not (dropped on both sides when
    pairing). `af_only_tables`: tables the store has that the seed lacks although dated within
    it, "leave-out" (not in the chain: a data correction, for later) or "append" (stepped after
    the post-seed tables, in date order). Q268 a (Sarah, 24 Oct 2026) keeps them out of the
    chains for now and declares them per map, so "leave-out" stands.

    The rest decide how the seed's own layout becomes step 0 (af.chain.seed), and apply whether
    or not the seed is bridged. `projection`: which of the seed's projections the chain
    continues, P[0] by default, named rather than deduced from the stresses -- in the Sep 2026
    round's maps as drawn, the lowest-stress projection is a different map in 6 of the 18.
    `bake_transformation`: apply
    that projection's transformation to its coordinates at step 0, so every later step is in the
    frame the seed was drawn in; the matrix is recorded in the step. `stress_tolerance`: how far
    the stress recomputed at step 0 may differ, relatively, from the stress the seed stores,
    before the chain refuses to start.

    `source_dates_from`: another chart to read the seed's per-layer dates from, for a seed that
    has titre layers but no source list of its own (4 of the 18 Feb 2026 round maps; the sibling
    `downloaded.raw.ace` the same chain wrote keeps the list). It supplies DATES ONLY -- the
    layout, the projections and the titres remain the seed's -- and
    `af.chain.bridge.seed_layer_dates` refuses it unless that chart holds the same layers as the
    seed: the same points in the same order and every layer's titres equal, which is what ties a
    layer to its table. Differences in the other fields (a passage, say) are counted and recorded
    in step 0 rather than refused.
    In those Feb maps the raw sibling's projections are a different, lower-stress layout, so a
    chain that took coordinates from there would quietly not be the map the round drew.

    `uncovered_layer_dates`: the seed layers no chain table covers, one date per layer, declared
    once someone has looked at them (a seed that read one table twice holds two layers for it).
    The chain refuses to start unless these match the uncovered layers it finds, exactly
    (af.chain.bridge.seed_coverage). A declaration, not a setting: it changes no map, so it is
    kept out of `to_json`, which keys every step and is compared with the published version.
    """

    bridge: bool
    drop_serum_id_prefix: str | None = None
    af_only_tables: str = "leave-out"
    projection: int = 0
    bake_transformation: bool = True
    stress_tolerance: float = STRESS_TOLERANCE
    source_dates_from: Path | None = None
    uncovered_layer_dates: tuple[datetime.date, ...] = ()

    def __post_init__(self) -> None:
        if self.projection < 0:
            raise ChainConfigError(f"[seed_chart] projection must be 0 or more: {self.projection}")
        if not self.stress_tolerance > 0:
            raise ChainConfigError(
                f"[seed_chart] stress_tolerance must be above 0: {self.stress_tolerance}"
            )
        if self.af_only_tables not in AF_ONLY_TABLES:
            raise ChainConfigError(
                f"[seed_chart] af_only_tables must be one of {AF_ONLY_TABLES}:"
                f" {self.af_only_tables!r}"
            )
        if not self.bridge and (
            self.drop_serum_id_prefix is not None or self.af_only_tables != "leave-out"
        ):
            raise ChainConfigError(
                "[seed_chart] drop_serum_id_prefix and af_only_tables apply only with bridge = true"
            )
        if bad := [d for d in self.uncovered_layer_dates if isinstance(d, datetime.datetime)]:
            raise ChainConfigError(
                f"[seed_chart] uncovered_layer_dates are dates, not times: {bad[0].isoformat()}"
            )

    def to_json(self) -> dict[str, Any]:
        """How the seed becomes the chain: part of every step's key, so a field added here would
        remake every published seeded step. The declaration is not part of it."""
        doc = asdict(self)
        del doc["uncovered_layer_dates"]
        # a Path is not JSON; the chain record keeps the resolved path as text, as first_map does
        doc["source_dates_from"] = (
            None if self.source_dates_from is None else str(self.source_dates_from)
        )
        return doc

    def key_json(self) -> dict[str, Any]:
        """As a step's key: `to_json` with the dates chart by name and content, never by where it
        was read. A path in the key made a chain run from a renamed folder remake every published
        step (11 Dec 2026: carried 0 of 6; Q694, chains use the previous work). The record
        (`to_json`, chain.json's config) still says where it was read."""
        doc = self.to_json()
        if self.source_dates_from is not None:
            doc["source_dates_from"] = {
                "file": self.source_dates_from.name,
                "sha256": sha256_path(self.source_dates_from),
            }
        return doc


@dataclass(frozen=True)
class ChainSettings:
    """The TOML schema."""

    name: str
    tables: TableSelection
    seed: int
    first_map: Path | None = None  # a seed chart with a projection (today's `first_source`)
    options: MapOptions = field(default_factory=MapOptions)
    select: Selection = field(default_factory=Selection)
    reference: list[Reference] = field(default_factory=list)
    # named changes to the merged chart's column bases before optimising (af.chain.adjust)
    adjust_column_bases: list[ColumnBasisAdjustment] = field(default_factory=list)
    # ("seed" is the random seed, so the seed chart's settings have their own table)
    seed_chart: SeedChart | None = None


@dataclass(frozen=True)
class TableRef:
    table_id: str  # e.g. <group>-20260904 or <group>-20240617.2
    path: Path
    date: datetime.date
    suffix: int  # 1 for the first table of a date
    warnings: tuple[str, ...] = ()  # the table's own warnings (tables store); not map content
    # Cells the table's own repeat merge turned into `*` (af.chain.tables.repeat_drops): these
    # vanish before the chain sees them, so they are carried here to be reported.
    repeat_drops: tuple[str, ...] = ()
    # Different samples sharing an identity key in the test; later ones marked DISTINCT
    distinct_marked: tuple[str, ...] = ()


@dataclass
class ChainConfig:
    """A resolved chain: settings plus the ordered table list."""

    name: str
    tables: list[TableRef]
    options: MapOptions = field(default_factory=MapOptions)
    seed: int = 0
    first_map: Path | None = None
    tables_source: dict[str, str] | None = None  # the store ref the tables came from
    remove: list[RemoveRule] = field(default_factory=list)  # applied to each table (select)
    # How the tables were chosen (dataset or directory, date_from/date_to, exclude), as written
    # in the chain file. For a merge_all map it IS the map's definition, so it is published.
    selection: dict[str, Any] | None = None
    # Ferret sera only (af.chart.sera), applied to every table before the merge
    sera_policy: SeraPolicy = field(default_factory=SeraPolicy)
    # measured against after the run; not a step parameter
    references: list[Reference] = field(default_factory=list)
    column_basis_adjustments: list[ColumnBasisAdjustment] = field(default_factory=list)
    drop_cells: list[DropCell] = field(default_factory=list)  # readings kept out of the map
    # points left out by their sequence, decided when the chain is loaded (af.chain.sequence_select)
    sequence_removals: SequenceRemovals | None = None
    # set when the order is "append-to-published" (af.chain.append): the published version kept,
    # late tables and acknowledged re-runs, for the records
    append: dict[str, Any] | None = None
    # the published version that order keeps, and the settings re-runs accepted: checked against
    # the steps' parameters when they are built (af.chain.append.check_settings); not a record
    append_published: Any = None
    rerun_settings: list[SettingsRerun] = field(default_factory=list)
    # how the seed chart is used (af.chain.bridge); only with first_map
    seed_chart: SeedChart | None = None
    # the table ids that become steps 1..n, in step order, when the loader has decided it (an
    # append-to-published chain, whose order is the published one's and not the dates'). None
    # leaves the order to the engine: a seed's post-seed tables, or the tables themselves.
    stepped: tuple[str, ...] | None = None
    # [[tables.rerun_from]]: re-runs from a published step, decided (af.chain.carry checks them
    # against today's tables before anything runs; af.chain.append against the published order)
    rerun_from: list[Any] = field(default_factory=list)

    @property
    def bridged(self) -> bool:
        return self.first_map is not None and self.seed_chart is not None and self.seed_chart.bridge

    @property
    def seeded(self) -> bool:
        """The seed is a map made elsewhere whose own tables the chain must not merge again:
        `first_map` with `[seed_chart]`. Without that table a `first_map` chain keeps its older
        meaning, every selected table merged onto the seed."""
        return self.first_map is not None and self.seed_chart is not None

    def __post_init__(self) -> None:
        if self.seed_chart is not None and self.first_map is None:
            raise ChainConfigError(f"{self.name}: [seed_chart] needs first_map, the seed chart")
        if self.column_basis_adjustments and not self.options.merge_all:
            raise ChainConfigError(
                f"{self.name}: column-basis adjustments apply to a merge_all map only (in a chain"
                " each step's merge would meet them again)"
            )
        if self.options.merge_all and self.first_map is not None:
            raise ChainConfigError(
                f"{self.name}: merge_all maps the tables from scratch; no first_map"
            )
        # Rules apply to each table as it enters a merge, never to the seed, whose points are
        # what was shipped (a rule on the seed would also unset its stress, which step 0 checks).
        # With [seed_chart] the chain steps only the tables after the seed, so a rule there has
        # tables of its own to act on; without it every selected table merges onto the seed and
        # a rule could not tell the seed's own tables from later ones.
        if self.sequence_removals is not None and self.first_map is not None and not self.seeded:
            raise ChainConfigError(
                f"{self.name}: select.by_sequence needs [seed_chart] to be used with"
                " first_map (the rules apply to the tables after the seed, not to the seed)"
            )
        round_only = [r.to_json() for r in self.remove if r.passage in ROUND_ONLY_PASSAGES]
        if round_only:
            raise ChainConfigError(
                f"{self.name}: select.remove passage {sorted(ROUND_ONLY_PASSAGES)} is for"
                f' validation round merges only; a chain uses passage = "egg": {round_only}'
            )
        if self.remove and self.first_map is not None and not self.seeded:
            raise ChainConfigError(
                f"{self.name}: select.remove needs [seed_chart] to be used with first_map (the"
                " rules apply to the tables after the seed, not to the seed)"
            )
        labels = [r.label for r in self.references]
        if len(set(labels)) != len(labels):
            raise ChainConfigError(f"{self.name}: two [[reference]] entries share a label")
        if not self.tables:
            raise ChainConfigError(f"{self.name}: no tables")
        ids = [t.table_id for t in self.tables]
        if len(set(ids)) != len(ids):
            raise ChainConfigError(f"{self.name}: duplicate table ids")
        order = [(t.date, t.suffix) for t in self.tables]
        if self.append is None and order != sorted(order):
            raise ChainConfigError(f"{self.name}: tables are not in (date, suffix) order")
        if self.append is not None and self.options.merge_all:
            raise ChainConfigError(
                f"{self.name}: append-to-published is for a chain of steps, not a merge_all map"
            )
        if self.append is not None and self.first_map is not None and not self.seeded:
            raise ChainConfigError(
                f"{self.name}: append-to-published needs [seed_chart] to be used with first_map"
                " (the published order is the order of the steps after the seed)"
            )
        if self.stepped is not None:
            selected = {t.table_id for t in self.tables}
            unknown = [tid for tid in self.stepped if tid not in selected]
            if unknown:
                raise ChainConfigError(
                    f"{self.name}: the step order names tables that are not selected:"
                    f" {', '.join(unknown)}"
                )

    def late(self, table_id: str) -> dict[str, Any] | None:
        """A late table's record (af.chain.append), or None."""
        return None if self.append is None else self.append["late_tables"].get(table_id)


# Options a chain file must state: their defaults are not neutral. Sarah, 2 Oct 2026: a map built
# with the silent default minimum_column_basis "none" differed from the round's (1280) unnoticed.
REQUIRED_OPTIONS = ("minimum_column_basis",)


def _require_explicit(path: Path) -> None:
    options = tomllib.loads(Path(path).read_text()).get("options", {})
    for new, old in PUBLISHED_NAMES.items():
        if old in options:
            raise ChainConfigError(f"{path}: [options] {old} is now called {new}")
    missing = [k for k in REQUIRED_OPTIONS if k not in options]
    if missing:
        raise ChainConfigError(
            f"{path}: [options] must state {', '.join(missing)} (e.g. minimum_column_basis ="
            ' "none"): its default is not neutral, so a chain file says what it means'
        )


def load_chain_config(
    path: Path, inputs_dir: Path | None = None, tables_store: Path | None = None
) -> ChainConfig:
    """`inputs_dir` receives the chart files made from store tables (the chain's own area);
    `tables_store` is the machine's store root (the run config's `[paths] store`)."""
    _require_explicit(path)
    s = load_config(path, ChainSettings)
    t = s.tables
    if t.store is not None:
        raise ChainConfigError(
            f"{path}: [tables] store is a machine setting; remove it and set [paths] store"
            " in the run config"
        )
    start, end = _date(t.date_from), _date(t.date_to)
    if t.dataset is not None and t.directory is None:
        from af.chain.tables import tables_from_store

        if inputs_dir is None or tables_store is None:
            raise ChainConfigError(f"{path}: store tables need an inputs directory and a store")
        ref, tables = tables_from_store(tables_store, t.dataset, inputs_dir, set(t.exclude))
        tables = [
            x
            for x in tables
            if (start is None or x.date >= start) and (end is None or x.date <= end)
        ]
        append, published, stepped = None, None, None
        if t.order == "append-to-published":
            tables, append, published, stepped = _append_order(
                path, t, tables, ref, tables_store, s.first_map, s.seed_chart
            )
        policy = _sera_policy(path, s.select)
        removals = (
            _sequence_removals(path, s.select, tables, ref, tables_store, policy)
            if s.select.sequence_rules
            else None
        )
        return ChainConfig(
            s.name,
            tables,
            s.options,
            s.seed,
            s.first_map,
            ref.to_json(),
            s.select.remove,
            _selection(t),
            policy,
            s.reference,
            s.adjust_column_bases,
            s.select.drop_cell,
            removals,
            append,
            published,
            list(t.rerun_settings),
            s.seed_chart,
            stepped,
            list(t.rerun_from),
        )
    if s.select.sequence_rules:
        raise ChainConfigError(
            f"{path}: select.by_sequence needs tables from the store (their rows say which"
            " sequence each point is)"
        )
    if t.order != "date":
        raise ChainConfigError(f"{path}: [tables] order = {t.order!r} needs tables from the store")
    if t.directory is not None and t.group is not None and t.dataset is None:
        tables = tables_from_directory(t.directory, t.group, start, end, set(t.exclude))
        return ChainConfig(
            s.name,
            tables,
            s.options,
            s.seed,
            s.first_map,
            None,
            s.select.remove,
            _selection(t),
            _sera_policy(path, s.select),
            s.reference,
            s.adjust_column_bases,
            s.select.drop_cell,
            seed_chart=s.seed_chart,
            rerun_from=list(t.rerun_from),
        )
    raise ChainConfigError(f"{path}: [tables] needs either dataset or directory + group")


def selected_table_ids(chain_path: Path, store_root: Path | None) -> list[str]:
    """The table ids a chain selects (``len`` of this is a chain job's ``sources``), read
    without running it. The loader writes a chart per store table into its inputs directory,
    so that is a throwaway one here: reading a selection leaves the work area and the store as
    they were (tested), which is what lets a job's checks run before the work area exists."""
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        cfg = load_chain_config(chain_path, Path(scratch), tables_store=store_root)
        return [t.table_id for t in cfg.tables]


def data_root(chain_path: Path) -> Path | None:
    """The data repo a chain file lives in: the directory holding chains/.

    Public because af.explore.overlay pins what this resolves (the sera markers file) into an
    explore run's effective config: a config read from another directory must not pick up a
    different data repo's rules.
    """
    return next((d.parent for d in chain_path.resolve().parents if d.name == "chains"), None)


def _sequence_removals(
    chain_path: Path,
    select: Selection,
    tables: list[TableRef],
    tables_ref: Any,
    store_root: Path,
    policy: SeraPolicy,
) -> SequenceRemovals:
    """Decide `[[select.by_sequence]]` on the chain's own tables (af.chain.sequence_select):
    the tables store's rows, the matcher's tables from the chain's data repo, and the pinned
    sequence versions, every one of which must be a published version of its dataset."""
    import json

    from af.chain.sequence_select import MatchRowSequencer, decide, store_inputs
    from af.chart.sera import non_ferret
    from af.seq.matching_rules import matching_rules
    from af.store.ref import StoreRef
    from af.store.store import Store
    from af.tables.model import Table
    from af.util.subtypes import subtypes

    store = Store.open(store_root)
    datasets = sorted(subtypes().keys())
    if sorted(select.sequences) != datasets:
        raise ChainConfigError(
            f"{chain_path}: [select.sequences] must pin every sequence dataset {datasets}, not"
            f" {sorted(select.sequences)}: the matcher reads them all"
        )
    pins = {}
    for dataset, version in select.sequences.items():
        manifest = store.dataset_dir("sequences", dataset) / "versions" / version / "MANIFEST.json"
        if not manifest.is_file():
            raise ChainConfigError(
                f"{chain_path}: sequences/{dataset}@{version} is not in the store"
            )
        pins[dataset] = StoreRef("sequences", dataset, version, sha256_path(manifest))
        store.resolve(pins[dataset])  # the version id is its manifest's hash: checked here
    root = data_root(chain_path)
    if root is None:
        raise ChainConfigError(
            f"{chain_path}: no chains/ directory above it for the matcher's rules"
        )
    rules = matching_rules(root)
    tables_dir = store.resolve(tables_ref) / "tables"

    def model(table_id: str) -> Table:
        text = (tables_dir / f"{table_id}.json").read_text(encoding="utf-8")
        return Table.from_json(json.loads(text))

    def kept(chart: Any) -> set[int]:
        if policy.mode == "keep":
            return set(range(chart.n_sera))
        gone = {j for j, _, _ in non_ferret(chart, list(policy.markers)).non_ferret}
        return {j for j in range(chart.n_sera) if j not in gone}

    inputs = store_inputs(tables, model, kept)
    rules_to_run = select.sequence_rules
    decisions = decide(rules_to_run, inputs, MatchRowSequencer(store, rules, pins))
    return SequenceRemovals(
        rules_to_run,
        decisions,
        {d: r.to_json() for d, r in sorted(pins.items())},
        tuple(i.to_json() for i in rules.inputs),
    )


def _append_order(
    chain_path: Path,
    t: TableSelection,
    tables: list[TableRef],
    ref: Any,
    store_root: Path,
    first_map: Path | None = None,
    seed_chart: SeedChart | None = None,
) -> tuple[list[TableRef], dict[str, Any], Any, tuple[str, ...] | None]:
    """`[tables] order = "append-to-published"` (af.chain.append): this chain dataset's published
    CURRENT version's order kept, today's new tables after it. Returns the tables, the record,
    the published version (for `check_settings` once the steps exist) and the step order.

    With a seed (`first_map` and `[seed_chart]`) only the tables after the seed are steps, so
    only those take part in the order: the seed's own tables are its bridge and are never
    stepped, this month or any month. The step order is returned separately because it is the
    published order, which the dates alone do not give.
    """
    import json

    from af.chain.__main__ import dataset_from_path
    from af.chain.append import Published, append_order, table_changes
    from af.store.ref import DatasetRetired, NoSuchDataset, StoreRef
    from af.store.store import Store
    from af.tables.model import Table

    dataset = dataset_from_path(chain_path)
    store = Store.open(store_root)
    try:
        current = store.current("chains", dataset)
    except NoSuchDataset:
        current = None  # the first version
    except DatasetRetired:
        current = None  # a re-run of a retired chain starts its order afresh (af.store.retire)
    today_dir = store.resolve(ref)
    today_doc = json.loads((today_dir / "index.json").read_text())
    today_sha = {x.table_id: sha256_path(x.path) for x in tables}  # what keys each step
    held_by_seed: list[TableRef] = []
    if first_map is not None and seed_chart is not None:
        held_by_seed, tables = _seed_tables(first_map, tables, seed_chart)
    published, old_dir = None, None
    if current is not None:
        vdir = store.resolve(current)
        doc = json.loads((vdir / "chain.json").read_text())
        old_dir = store.resolve(StoreRef.from_json(doc["config"]["tables_source"]))
        steps = doc["steps"]
        seed_sha = None
        if doc["config"].get("first_map") is not None:
            # step 0 is the seed, not a table: it keys the chain but is not part of the order
            seed_sha = _step_seed_sha(vdir / steps[0]["directory"])
            steps = steps[1:]
        published = Published(
            current.version,
            [(s["table_id"], _step_table_sha(vdir / s["directory"])) for s in steps],
            vdir,
            seed_sha,
        )
        _check_seed_unchanged(dataset, published, first_map)

    def read(directory: Path, table_id: str) -> Table:
        text = (directory / "tables" / f"{table_id}.json").read_text(encoding="utf-8")
        return Table.from_json(json.loads(text))

    def changes(table_id: str) -> dict[str, Any]:
        assert old_dir is not None
        got = table_changes(read(old_dir, table_id), read(today_dir, table_id))
        return got or {"chart (map content the same: an af chart-format change)": 1}

    def why_dropped(table_id: str) -> tuple[str, str]:
        if table_id in today_doc["tables"]:
            if table_id in t.exclude:
                return "excluded", "excluded by the chain file ([tables] exclude)"
            return "excluded", "outside the chain file's date_from/date_to"
        retired = today_doc.get("retired", {}).get(table_id)
        if retired is None:
            return "retired", "no longer in the tables store"
        heirs = [
            tid for tid, e in today_doc["tables"].items()
            if e.get("source_key") == retired.get("source_key")
        ]  # fmt: skip
        if heirs:
            return "retired", f"retired; its source ({retired.get('source_key')}) is now {heirs[0]}"
        return "retired", (
            f"retired with no successor in this dataset (source {retired.get('source_key')}): gone"
            " from the source, or moved to another group"
        )

    order: Order = append_order(
        dataset, published, tables, today_sha, t.rerun_from, changes, why_dropped
    )
    record = order.to_json(published)
    if t.rerun_settings:
        record["rerun_settings"] = [
            {"keys": r.keys, "decided": r.decided} for r in t.rerun_settings
        ]
    if held_by_seed:
        record["seed_tables"] = len(held_by_seed)
        # the tables selected today are the seed's and the stepped ones together; the step order
        # is the stepped ones' alone, so it is recorded (and returned) in its own right
        return (
            [*held_by_seed, *order.tables],
            record,
            published,
            tuple(x.table_id for x in order.tables),
        )
    return order.tables, record, published, None


def _seed_tables(
    first_map: Path, tables: list[TableRef], seed_chart: SeedChart
) -> tuple[list[TableRef], list[TableRef]]:
    """Split today's tables into the ones the seed holds and the ones a step would merge, by the
    seed chart's own source list (so the split cannot drift from the file it describes)."""
    from af.chain.bridge import BridgeError, seed_layer_dates, seed_split
    from af.chart.ace import read_chart

    try:
        dates = seed_layer_dates(
            read_chart(first_map), first_map, seed_chart.source_dates_from
        ).dates
    except (BridgeError, OSError, ValueError) as e:
        raise ChainConfigError(f"{first_map}: cannot read the seed's tables: {e}") from None
    split = seed_split(dates, tables)
    stepped = list(split.post_seed)
    if seed_chart.af_only_tables == "append":
        stepped += split.af_only  # at the end: back-dated arrivals (Q164 "cut-off only")
    held = [x for x, _ in split.in_seed]
    if seed_chart.af_only_tables == "leave-out":
        # Q268 a: a table the store has and the seed lacks, dated within it, stays out of the
        # chain as a data correction for later. Out of the steps, but counted for the declaration.
        held += split.af_only
        held.sort(key=lambda x: (x.date, x.suffix))
    return held, stepped


def _step_seed_sha(step: Path) -> str:
    """The seed chart a published step 0 was built from, as its record names it."""
    import json

    record = json.loads((step / "step.json").read_text())
    return str(record.get("source_sha256") or "")


def _check_seed_unchanged(dataset: str, published: Any, first_map: Path | None) -> None:
    """A month's run must continue the published chain, so its seed must be the published seed.
    A different seed would rebase every step on another map while reusing the published steps."""
    if first_map is None or not published.seed_sha256:
        return
    today = sha256_path(Path(first_map))
    if today != published.seed_sha256:
        raise ChainConfigError(
            f"{dataset}: the seed chart is not the one the published chain {published.version} was"
            f" built from ({first_map}: {today[:12]}, published {published.seed_sha256[:12]});"
            " nothing was run. Every step stands on that seed, so a new seed is a new chain:"
            " publish it as its own first version rather than appending to this one"
        )


def _step_table_sha(step: Path) -> str:
    """The table chart a published step was built from: its step.json `table_sha256`, or for a
    first step without one, its build's one input."""
    import json

    record = json.loads((step / "step.json").read_text())
    if record.get("table_sha256"):
        return str(record["table_sha256"])
    inputs = json.loads((step / f"{CHOSEN_PROVENANCE}").read_text())["inputs"]
    return str(inputs[-1]["sha256"])


def _sera_policy(chain_path: Path, select: Selection) -> SeraPolicy:
    """The ferret-only policy with its markers file: `[select] non_ferret_markers`, or else
    rules/sera/non_ferret_markers.tsv in the data repo the chain file lives in (the directory
    holding chains/). The file is required either way."""
    path = select.non_ferret_markers
    if path is None:
        root = data_root(chain_path)
        if root is None:
            raise ChainConfigError(
                f"{chain_path}: no [select] non_ferret_markers and no chains/ directory above it"
            )
        path = root / "rules" / "sera" / "non_ferret_markers.tsv"
    markers = read_markers(path)  # missing or malformed: an error
    return SeraPolicy(
        select.non_ferret_sera,
        select.non_ferret_reason,
        tuple(markers),
        str(path),
        sha256_path(path),
    )


def _selection(t: TableSelection) -> dict[str, Any]:
    """The chain file's [tables] as written (store excluded: refused above)."""
    out = {k: v for k, v in asdict(t).items() if k != "store" and v not in (None, [])}
    if out.get("order") == "date":  # the default, written only when chosen otherwise
        del out["order"]
    return {k: str(v) if isinstance(v, Path) else v for k, v in out.items()}


def _date(text: str | None) -> datetime.date | None:
    return None if text is None else datetime.date.fromisoformat(text)


# af writes a date's second table as `<group>-<date>.2.ace`; AD and whocc-tables write the same
# table as `<group>-<date>_002.ace`, and AD's own source lists mark it `"D": "<date>.2"`. Both
# spellings are read here, with the same meaning: `_002` is suffix 2.
_TABLE_NAME = re.compile(
    r"^(?P<group>.+)-(?P<date>\d{8})(?:\.(?P<suffix>\d+)|_(?P<ad_suffix>\d+))?\.ace$"
)


def tables_from_directory(
    directory: Path,
    group: str,
    date_from: datetime.date | None = None,
    date_to: datetime.date | None = None,
    exclude: set[str] = frozenset(),  # type: ignore[assignment]
) -> list[TableRef]:
    """A group's `.ace` tables, ordered by parsed (date, suffix); never by string or index.

    Every id in `exclude` must name a table of the group: an exclusion that matches
    nothing is a mistake in the config (design rule 1).
    """
    everything: list[TableRef] = []
    for path in sorted(Path(directory).glob(f"{group}-*.ace")):
        m = _TABLE_NAME.match(path.name)
        if m is None:
            # Skipping a name this pattern does not know used to be silent, and that hid AD's
            # `<group>-<date>_002.ace` tables from every chain that read a directory: the chain
            # ran, a step short, and said nothing (design rules 1 and 4). The glob means the
            # name starts with this group's own prefix, so it is meant to be one of its tables.
            raise ChainConfigError(
                f"{path.name}: not a table name for {group}. A chain reads"
                f" <group>-<date>.ace, <group>-<date>.N.ace or <group>-<date>_00N.ace from"
                f" {directory}; rename it or move it out of the directory."
            )
        if m["group"] != group:
            continue  # another group whose name begins with this one's
        date = datetime.datetime.strptime(m["date"], "%Y%m%d").date()
        suffix = int(m["suffix"] or m["ad_suffix"] or 1)
        clash = next((t for t in everything if (t.date, t.suffix) == (date, suffix)), None)
        if clash is not None:
            raise ChainConfigError(
                f"{clash.path.name} and {path.name} in {directory} are both table {suffix} of"
                f" {date}: one table cannot be read twice, and which titres are meant is"
                " ambiguous. Keep one spelling of the name."
            )
        everything.append(TableRef(path.name[: -len(".ace")], path, date, suffix))
    unmatched = set(exclude) - {t.table_id for t in everything}
    if unmatched:
        raise ChainConfigError(f"exclusions match no table: {sorted(unmatched)}")
    chosen = [
        t
        for t in everything
        if t.table_id not in exclude
        and (date_from is None or t.date >= date_from)
        and (date_to is None or t.date <= date_to)
    ]
    if not chosen:
        raise ChainConfigError(f"no tables for {group} in {directory} ({date_from}..{date_to})")
    return sorted(chosen, key=lambda t: (t.date, t.suffix))


def config_to_json(cfg: ChainConfig) -> dict[str, Any]:
    return {
        "name": cfg.name,
        "seed": cfg.seed,
        "first_map": None if cfg.first_map is None else str(cfg.first_map),
        **({"seed_chart": cfg.seed_chart.to_json()} if cfg.seed_chart is not None else {}),
        **(
            {
                "seed_uncovered_layer_dates": [
                    d.isoformat() for d in cfg.seed_chart.uncovered_layer_dates
                ]
            }
            if cfg.seed_chart is not None and cfg.seed_chart.uncovered_layer_dates
            else {}
        ),
        "tables_source": cfg.tables_source,
        "options": option_parameters(cfg.options),
        **({"select_remove": [r.to_json() for r in cfg.remove]} if cfg.remove else {}),
        **({"select_drop_cell": [r.to_json() for r in cfg.drop_cells]} if cfg.drop_cells else {}),
        **(
            {"select_by_sequence": cfg.sequence_removals.to_json()}
            if cfg.sequence_removals is not None
            else {}
        ),
        **({"selection": cfg.selection} if cfg.selection else {}),
        **({"append": cfg.append} if cfg.append is not None else {}),
        "non_ferret_sera": cfg.sera_policy.to_json(),
        **(
            {"column_basis_adjustments": [a.to_json() for a in cfg.column_basis_adjustments]}
            if cfg.column_basis_adjustments
            else {}
        ),
        **(
            {
                "references": [
                    {"label": r.label, "chart": r.chart, "starts": r.starts} for r in cfg.references
                ]
            }
            if cfg.references
            else {}
        ),
        "tables": [
            {
                "table_id": t.table_id,
                "path": str(t.path),
                "date": t.date.isoformat(),
                "suffix": t.suffix,
                "warnings": list(t.warnings),
                **({"repeat_drops": list(t.repeat_drops)} if t.repeat_drops else {}),
                **({"distinct_marked": list(t.distinct_marked)} if t.distinct_marked else {}),
            }
            for t in cfg.tables
        ],
    }
