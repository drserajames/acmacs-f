"""Build a round's antigenic map figures from its config.

One command, every input explicit, nothing read from the environment (design rule 4):

    python -m af.map.build --config <round>/config/maps.toml --store <root> --out <figures>

Writes ``map/<folder>/<window>/<version>/figure.pdf`` and ``figure.i7.json`` under ``--out``,
and once per map ``map/<folder>/drawn.ace``: the map as drawn, saved as a chart (af.map.drawn,
Q648), whose sha256 every figure of the map records. Writes nothing outside ``--out``, and exits
non-zero if any map fails. Each map prints one line.

What happens to a map, in the order the steps require:
layout (a chain's last step, or a bring-up stand-in) → named moves → named hides → orientation
to the previous round's drawn points, plus any named rotation → the drawn chart saved → vaccines
from the curated list → style → frame (avoiding the legend it will draw) → labels → PDF → I7.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from af.chart.ace import content_hash, read_chart
from af.chart.column_bases import (
    ColumnBaseOverride,
    ColumnBaseOverrideError,
    apply_column_base_override,
    table_only_bases,
)
from af.chart.model import Chart
from af.chart.sera import FERRET_ONLY, Marker, non_ferret, read_markers
from af.geo.colours import DotStyle
from af.map.addenda import (
    AddendaConfig,
    AddendaContext,
    MapPage,
    load_addenda,
    run_addenda,
)
from af.map.colouring import ChartSequences, MapColouringError, StoreColours
from af.map.config import (
    RECORDED,
    TARGET_SHIPPED,
    BlockOffsetConfig,
    FrameShiftConfig,
    HideConfig,
    MapConfig,
    MapsConfig,
    MoveConfig,
    MoveToConfig,
    RecordedFrameConfig,
    TitlesConfig,
    VaccineMarksFrom,
    parse_substitutions,
)
from af.map.curate import (
    SETTLED_AT_START,
    BlockOffset,
    CurationError,
    MoveOverride,
    MoveToOverride,
    MoveToResult,
    apply_block_offset,
    near_cap_flags,
)
from af.map.curate import apply_moves as curate_moves
from af.map.curate import apply_moves_to as curate_moves_to
from af.map.drawn import DrawnChartError, drawn_chart, save_drawn_chart
from af.map.editor import editor_path, save_name
from af.map.figure import chart_points, unparsed_passages
from af.map.finish import EditorRequest, finish_map, shared_frame
from af.map.hand import load_hand_labels
from af.map.labels import LabelAbbreviations, label_text
from af.map.new_antigens import new_antigen_styles, outlines_on_page
from af.map.orient import (
    Orientation,
    OrientationError,
    RotationOverride,
    drawn_pairs,
    orient,
    recorded,
    rows_with_coordinates,
)
from af.map.pins import PinError
from af.map.pins import verify as verify_pin
from af.map.region import FRAME_TEXT, RegionConfig, select_rows
from af.map.render import DEFAULT_LOOK, PointStyle
from af.map.shipped_vaccines import ShippedVaccineError, load_shipped_vaccines, shipped_marks
from af.map.style import ColourRow, ColourScheme, PointIn, SequenceLink, Window
from af.map.vaccines import (
    MapAntigen,
    VaccineChoice,
    VaccineDisable,
    VaccineReport,
    select_vaccines,
)
from af.map.viewport import Frame, FrameError, from_y_down
from af.store.busy import ReadGuard
from af.store.ref import StoreError, StoreRef
from af.store.store import Store
from af.tables.passage import split_passage_date
from af.util.artefacts import sha256_path
from af.util.fonts import FigureFonts, load_fonts
from af.util.subtypes import Subtype

FloatArray = NDArray[np.float64]

#: Where the non-ferret sera markers live under the acmacs-f-data checkout (af_data).
SERA_MARKERS = Path("rules/sera/non_ferret_markers.tsv")


class BuildError(RuntimeError):
    """A map could not be built. The message says which map and why."""


# ---------------------------------------------------------------- chart helpers


def designation(a: Any) -> str:
    """A point as a person reads it, with the passage's date stripped: the form overrides use."""
    return " ".join(
        p for p in (a.name, a.reassortant, *a.annotations, split_passage_date(a.passage)[0]) if p
    )


def point_designations(chart: Chart) -> list[str]:
    """How a move_to names its movers: every point of the map, ANTIGENS THEN SERA, in the order
    the layout holds them, so a row of this list is a row of the layout.

    Sarah, Q477 (6 Dec 2026): "af should be able to move sera, implement if not currently
    possible". A stranded serum cannot be settled by moving antigens: on TC2 h3-neut-crick the
    group that sits apart is an antigen and the two sera of its own strains, and moving the
    antigen alone is undone by the relax, because its sera hold it where it was.

    Antigens are named as :func:`mover_designations` names them. Sera take the same designation,
    told apart by their serum id where several share one ("<name> <passage> <serum id>"): a
    strain is bled from more than one ferret, so a serum name alone is often not unique. A name
    that would match a point of each kind is left ambiguous on purpose: :func:`match_movers`
    refuses it rather than guess which was meant.
    """
    antigens = mover_designations(chart)
    plain = [designation(s) for s in chart.sera]
    shared = {d for d, n in Counter(plain).items() if n > 1}
    sera = [
        f"{d} {s.serum_id}" if d in shared and s.serum_id else d
        for s, d in zip(chart.sera, plain, strict=True)
    ]
    return antigens + sera


def mover_designations(chart: Chart) -> list[str]:
    """How a move or block names its movers: each antigen's designation, date stripped, except
    where several preparations share it, which are told apart by their passage date as the chart
    writes it ("<name> MDCK2 (2020-01-12)"). A shared name could only ever match several
    antigens, which a mover refuses (design rule 1), so a group with twin preparations could not
    all be moved (Sarah, Q284 b, 31 Oct 2026: move all 48). Hides keep the dateless form: a hide
    by name means every preparation of it."""
    plain = [designation(a) for a in chart.antigens]
    shared = {d for d, n in Counter(plain).items() if n > 1}
    return [
        " ".join(p for p in (a.name, a.reassortant, *a.annotations, a.passage) if p)
        if d in shared else d
        for a, d in zip(chart.antigens, plain, strict=True)
    ]  # fmt: skip


def clade_labels(a: Any) -> frozenset[str]:
    """Clade and aa labels the chart carries for this antigen (semantic attribute "C")."""
    return frozenset((a.extra.get("T") or {}).get("C") or ())


def table_counts(chart: Chart) -> tuple[list[int], list[dt.date | None]]:
    """Per antigen: in how many source tables it has a titre, and the latest such table's date."""
    n = chart.n_antigens
    counts = [0] * n
    latest: list[dt.date | None] = [None] * n
    sources = chart.info.get("S") or []
    for k, layer in enumerate(chart.titres.layers):
        when = _compact(sources[k]) if k < len(sources) else None
        # ONE per table, not one per titre: this decides which preparation of a vaccine strain is
        # marked, and counting titres would let a strain tested against many sera in one table
        # outrank one tested in many tables.
        in_this_table = {i for i, _j in layer}
        for i in in_this_table:
            counts[i] += 1
            previous = latest[i]
            if when is not None and (previous is None or when > previous):
                latest[i] = when
    return counts, latest


def _compact(source: dict[str, Any]) -> dt.date | None:
    """Table dates appear as 20260909, 20260909.002 or 2026-09-09; parse, never sort as text."""
    raw = str(source.get("D", "")).split(".")[0].replace("-", "")
    if len(raw) < 8 or not raw[:8].isdigit():
        return None
    return dt.date(int(raw[:4]), int(raw[4:6]), int(raw[6:8]))


def scheme_from_chart(chart: Chart, name: str) -> ColourScheme:
    """Bring-up: read the colour rows a chart already carries (`R` plot specs).

    Workstream 4's user colour schemes replace this; until then the round's own scheme is the
    only source, and the figure's provenance says so.
    """
    styles = chart.extra.get("R") or {}
    style = styles.get("-" + name) or styles.get(name)
    if style is None:
        raise BuildError(f"chart has no colour scheme {name!r}")
    rows = []
    for m in style.get("A", ()):
        sel = m.get("T") or {}
        if m.get("A") in (1, True) and set(sel) == {"C"} and "L" in m and "F" in m:
            rows.append(ColourRow(m["L"]["t"], m["F"], frozenset({sel["C"]})))
    if not rows:
        raise BuildError(f"colour scheme {name!r} has no clade rows")
    return ColourScheme(f"chart {name}", tuple(rows))


def _labels_by_designation(chart: Chart) -> dict[str, frozenset[str]]:
    """Clade labels from a chart, keyed by designation (bring-up stand-in for assignment)."""
    out: dict[str, frozenset[str]] = {}
    for a in chart.antigens:
        labels = clade_labels(a)
        if labels:
            out[designation(a)] = labels
    return out


def chart_subtype(chart: Chart) -> Subtype:
    """The chart's row in af's subtype table: :func:`af.map.colouring.chart_subtype`, the one
    copy of the rule (majority lineage), with its error as a build error."""
    from af.map.colouring import chart_subtype as from_chart

    try:
        return from_chart(chart)
    except MapColouringError as exc:
        raise BuildError(str(exc)) from exc


def lineage_minority(chart: Chart, row: Subtype) -> dict[str, Any]:
    """Antigens whose lineage code is not the map's, by code, with a few names: drawn as the
    chart has them, and reported (flagged means reported, not excluded)."""
    other = [a for a in chart.antigens if str(a.extra.get("L", "")) != row.ace_lineage]
    if not other:
        return {}
    by_code = Counter(str(a.extra.get("L", "")) or "none" for a in other)
    return {
        "map_lineage": row.ace_lineage,
        "other": dict(sorted(by_code.items())),
        "examples": sorted({a.name for a in other})[:5],
    }


def title_lab(field: str, labs: dict[str, str]) -> str:
    """The lab a title names, from the chart's lab field.

    A merged chart's lab field (c.i.l) may join the spellings of its source tables with '+'
    ('CRICK+Crick'): each '+'-separated part is a lab name, and either spelling is the chart's lab
    (03-tables' wording, af.report.compare.tables.lab_tokens). Each part is named as [titles]
    labs say; parts that name the same lab collapse to one, and only labs that stay different
    are joined. A field value, not a fault: the chart is never rewritten.
    """
    names: list[str] = []
    for part in field.split("+"):
        name = labs.get(part, part)
        if part and name not in names:
            names.append(name)
    return "+".join(names)


def map_title(chart: Chart, configured: str | None, titles: TitlesConfig | None = None) -> str:
    """The map's own title (a map's configured one wins), named as the round's [titles] say."""
    if configured:
        return configured
    titles = titles or TitlesConfig()
    info = chart.info
    subtype = chart_subtype(chart).name
    lab = title_lab(info.get("l", ""), titles.labs)
    assay = ""
    if subtype in titles.assay_subtypes:
        code = info.get("A", "")
        if code not in titles.assays:
            raise BuildError(f"titles: assay {code!r} of a {subtype} map has no word in assays")
        assay = f" {titles.assays[code]}"
    return f"{lab} {subtype}{assay} by clade"


# ---------------------------------------------------------------- steps


def chain_chart(
    store: Store, dataset: str, until_table: str | None = None
) -> tuple[Chart, StoreRef, Path]:
    """The chart of a chain's CURRENT version: its last step, or the step after ``until_table``.

    Resolved at run time: a pinned version goes stale the moment the chain is rebuilt, and the
    report builder refuses a stale figure. ``until_table`` names a table id; it must match
    exactly one step (design rule 1), and a step index is never accepted (rule 2).
    """
    return _chain_step_chart(store, dataset, store.current("chains", dataset), until_table)


def chain_version_chart(store: Store, dataset: str, version: str) -> tuple[Chart, StoreRef, Path]:
    """The chart of one named chain version (its last step): a report's map as it was drawn,
    which a later report compares with (af.map.new_antigens). The version is pinned, not CURRENT."""
    from af.store.manifest import MANIFEST, Manifest
    from af.store.store import VERSIONS

    manifest = store.dataset_dir("chains", dataset) / VERSIONS / version / MANIFEST
    if not manifest.is_file():
        raise BuildError(f"no chain version chains/{dataset}@{version} in the store")
    ref = StoreRef("chains", dataset, version, Manifest.from_bytes(manifest.read_bytes()).sha256())
    return _chain_step_chart(store, dataset, ref, None)


def chain_input_chart(store: Store, chain_input: dict[str, Any]) -> tuple[Chart, Path]:
    """The chart a figure was drawn from, read back from its I7's ``inputs["chain"]`` record:
    the pinned chain version and step, checked against the recorded content hash (rule 5)."""
    ref = StoreRef.from_json({k: chain_input[k] for k in ("kind", "dataset", "version",
                                                         "manifest_sha256")})  # fmt: skip
    chart, _, ace = _chain_step_chart(store, ref.dataset, ref, chain_input.get("until_table"))
    if content_hash(ace) != chain_input["sha256"]:
        raise BuildError(f"{ace}: content hash differs from the figure's record")
    return chart, ace


def _chain_step_chart(
    store: Store, dataset: str, ref: StoreRef, until_table: str | None
) -> tuple[Chart, StoreRef, Path]:
    root = store.resolve(ref)
    steps = json.loads((root / "chain.json").read_text())["steps"]
    if not steps:
        raise BuildError(f"chain {dataset} has no steps")
    if until_table is None:
        step = steps[-1]
    else:
        found = [s for s in steps if s["table_id"] == until_table]
        if len(found) != 1:
            raise BuildError(
                f"chain {dataset}@{ref.version}: chain_until table {until_table!r} matches "
                f"{len(found)} steps (needs exactly 1)"
            )
        step = found[0]
    ace = root / step["directory"] / step["chosen_file"]
    return read_chart(ace), ref, ace


def refusal_message(folder: str, kind: str, name: str, why: object) -> str:
    """A hand move the guards refused. Only the figure used to say so and the build carried on
    with an unmoved map (design rule 3); now it stops unless the rule is ``optional = true``."""
    return (
        f"{folder}: {kind} {name!r} was refused ({why}); the map would be drawn without it. "
        "Fix the rule, or mark it optional = true if drawing without it is intended"
    )


def refuse_unless_optional(cfg: MapConfig, move_reports: Sequence[Mapping[str, Any]]) -> None:
    """Stop the build at the first refused ``moves`` rule that is not optional. The reports run
    in rule order and name the rule, so they are matched by name, not by position."""
    optional = {m.name: m.optional for m in cfg.moves}
    for report in move_reports:
        name = str(report["override"])
        if report.get("applied") is False and not optional[name]:
            raise BuildError(refusal_message(cfg.folder, "move", name, report.get("why")))


def hand_move_counts(decisions: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Per kind of rule that ran (moves, blocks): how many applied, how many were refused (only
    optional rules get this far) and how many applied but changed nothing."""
    out: dict[str, dict[str, int]] = {}
    for kind in ("moves", "blocks"):
        rows = decisions.get(kind) or []
        if not rows:
            continue
        out[kind] = {
            "applied": sum(1 for r in rows if r.get("applied")),
            "refused": sum(1 for r in rows if r.get("applied") is False),
            "no_op": sum(1 for r in rows if r.get("no_op")),
        }
    return out


def _region_sequences(chart: Chart, cfg: MapConfig, colours: StoreColours | None) -> ChartSequences:
    """The sequence join a region's amino-acid test reads: the one the colours come from."""
    if colours is None:
        raise BuildError(
            f"{cfg.folder}: a region's substitutions need the sequence join the colours come "
            "from; this map has no store colouring"
        )
    try:
        return colours.for_sequences(chart)
    except (MapColouringError, ValueError) as exc:
        raise BuildError(f"{cfg.folder}: region substitutions: {exc}") from exc


def check_frame(
    at: str,
    cfg: MapConfig,
    config: MapsConfig,
    reference: str | None,
    frame_rotations: tuple[str, ...] | None,
    what: str,
) -> None:
    """Refuse a number that was read in another frame than this build draws in: the round the map
    orients to, and the rotations in force. Coordinates read in one frame mean nothing in
    another, for an [x, y] target and for a region's vertices alike (design rule 6: one check)."""
    if config.defaults.orientation_reference == RECORDED:
        # the frame is the chart's own recorded orientation: no round is named, and a number read
        # against a fitted round's frame means nothing here (and the other way round)
        if reference != RECORDED:
            raise BuildError(
                f"{at} was decided against {reference!r}, but this build draws each chart in the "
                f'orientation it records: state {what} with reference = "{RECORDED}"'
            )
    else:
        previous_round = config.defaults.previous_round
        if previous_round is None or not (previous_round / cfg.folder / "styled.ace").is_file():
            raise BuildError(
                f"{at}: {what} is read in the frame of the previous round it was decided "
                "against, but this build orients to none"
            )
        if reference != previous_round.name:
            raise BuildError(
                f"{at} was decided against {reference}, but this build orients to "
                f"{previous_round.name}: re-decide it against {previous_round.name}"
            )
    in_force = tuple(r.name for r in cfg.rotations)
    if frame_rotations != in_force:
        raise BuildError(
            f"{at}: its coordinates were read with rotations {list(frame_rotations or ())}, but "
            f"the map now has {list(in_force)}: re-read them in the current frame"
        )


class RegionPicker:
    """Resolves each rule's ``mover_region`` to chart rows, on the layout as the rules before it
    left it (af.map.region). One per map build, shared by moves, moves_to and blocks; its
    ``records`` are the counts and the polygon, with the frame in words, in rule order."""

    def __init__(
        self,
        chart: Chart,
        cfg: MapConfig,
        config: MapsConfig,
        sequences: Callable[[], ChartSequences],
        layout: np.ndarray,
        scheme: ColourScheme | None = None,
        painted: Sequence[str | None] = (),
    ) -> None:
        self.chart, self.cfg, self.config, self._sequences = chart, cfg, config, sequences
        self._scheme, self._painted = scheme, painted
        self.designations = point_designations(chart)
        self.records: list[dict[str, Any]] = []
        # The map as it stood before any hand move: the one layout the frame is read from.
        self._layout0 = np.array(layout, dtype=float)
        self._frame: Orientation | None = None

    def frame(self, at: str, region: RegionConfig) -> Orientation:
        """THE frame of every step of a recipe: the fit read ONCE, on the layout before step 1.

        AD never refits between the steps of a recipe: its numbers are read in one frame, and
        only a rotate, a flip or a reset recalculates it. A refit after each step (the rows just
        moved left out, or every row kept in) turned the frame 23.7 deg by step 2 on a map where
        the first steps moved most of the points, and a target carried through a different fit
        than its region landed 2.4 u from where it was stated (08, Q700). So a region, a
        ``to_position`` and an [x, y] target of a region rule all read this one fit.
        """
        check_frame(at, self.cfg, self.config, region.reference, region.frame_rotations,
                    "a region")  # fmt: skip
        if self._frame is None:
            ori = orientation_for(
                self.chart, self._layout0, self.cfg, self.config, self.cfg.clade_scheme
            )
            assert ori is not None  # check_frame found a previous round or the recorded frame
            self._frame = ori
        return self._frame

    def drawn(self, at: str, region: RegionConfig, layout: np.ndarray) -> np.ndarray:
        """The layout in the drawn frame the region's vertices were read in."""
        ori = self.frame(at, region)
        return layout @ ori.matrix + ori.translation

    def passes(self, at: str, region: RegionConfig) -> tuple[np.ndarray, dict[str, Any]]:
        """Which antigens satisfy ``region.substitutions`` (all of them), and the counts. A point
        with no sequence, or whose sources disagree or stop short of a position, does not pass and
        is counted apart: a predicate no one can answer must not select a point on no evidence."""
        subs = parse_substitutions(at, region.substitutions)
        positions = tuple(pos for pos, _ in subs)
        ok = np.zeros(self.chart.n_antigens, dtype=bool)
        tested = disputed = short = none = 0
        for i, residues in enumerate(self._sequences().residues_at(positions)):
            if residues is None:
                none += 1
            elif not residues.answers(positions):
                if any(pos in residues.disputed for pos in positions):
                    disputed += 1
                else:
                    short += 1
            else:
                tested += 1
                ok[i] = all(residues.at[pos] == want for pos, want in subs)
        return ok, {"substitutions": list(region.substitutions), "tested": tested,
                    "no_sequence": none, "sequence_disputed": disputed,
                    "sequence_too_short": short}  # fmt: skip

    def shift_to(
        self,
        name: str,
        region: RegionConfig,
        layout: np.ndarray,
        rows: Sequence[int],
        position: tuple[float, float],
    ) -> np.ndarray:
        """The raw-layout shift that lands the per-axis median of ``rows`` (read in the drawn
        frame, where the position was stated) on ``position``. The medians are taken where the
        position is stated: a per-axis median is not preserved by a turn, so reading the block's
        in the raw frame would land it somewhere else. The frame is the recipe's one frame
        (:meth:`frame`)."""
        at = f"{self.cfg.folder}: block {name!r}"
        ori = self.frame(at, region)
        drawn = layout[list(rows)] @ ori.matrix + ori.translation
        shift_drawn = np.asarray(position, dtype=float) - np.median(drawn, axis=0)
        return shift_drawn @ ori.matrix.T  # a vector: the turn only, no translation

    def painted_as(self, at: str, legend: str) -> tuple[np.ndarray, dict[str, Any]]:
        """Which antigens the colour scheme paints as the legend row ``legend``: the same reading
        ``target_legend`` uses, so "painted 189R" means what the legend's 189R row draws."""
        row = None
        if self._scheme is not None:
            row = next((r for r in self._scheme.rows if r.legend == legend), None)
        if row is None:
            raise BuildError(f"{at}: region_legend {legend!r} is not a legend row of the scheme")
        want = row.colour.lower()
        ok = np.array([c is not None and c.lower() == want for c in self._painted], dtype=bool)
        return ok, {"legend": legend, "painted_as_legend": int(ok.sum())}

    def pick(self, kind: str, name: str, region: RegionConfig, layout: np.ndarray) -> list[int]:
        at = f"{self.cfg.folder}: {kind} {name!r}"
        drawn = self.drawn(at, region, layout)
        passes: np.ndarray | None = None
        predicate: dict[str, Any] = {}
        if region.substitutions:
            passes, predicate = self.passes(at, region)
        if region.legend:
            painted_ok, painted_rec = self.painted_as(at, region.legend)
            passes = painted_ok if passes is None else passes & painted_ok
            predicate = {**predicate, **painted_rec}
        eligible = rows_with_coordinates(layout)
        try:
            sel = select_rows(drawn, self.chart.n_antigens, region, self.designations,
                              passes=passes, eligible=eligible)  # fmt: skip
        except ValueError as exc:
            raise BuildError(f"{at}: {exc}") from exc
        self.records.append(
            {"rule": f"{kind} {name}", "frame": FRAME_TEXT, "reference": region.reference,
             "frame_rotations": list(region.frame_rotations),
             "vertices": [list(v) for v in region.vertices], "select": region.select,
             "inside_polygon": {"antigens": sel.inside_antigens, "sera": sel.inside_sera},
             "selected": len(sel.rows), "skipped_no_coordinates": sel.skipped,
             "selected_sharing_a_designation": sel.shared_designation,
             **({"predicate": predicate} if predicate else {}),
             "designations": [self.designations[i] for i in sel.rows]}
        )  # fmt: skip
        return list(sel.rows)

    def rows_for(self, kind: str, rules: Sequence[Any]) -> Any:
        """The ``region_rows`` hook curate's loops take for ``rules`` of one kind."""

        def rows(k: int, layout: np.ndarray) -> list[int] | None:
            region = rules[k].region
            return None if region is None else self.pick(kind, rules[k].name, region, layout)

        return rows


def apply_moves(
    chart: Chart,
    layout: np.ndarray,
    cfg: MapConfig,
    scheme: ColourScheme,
    painted: Sequence[str | None],
    relax: Any,
    stress: Any,
    picker: RegionPicker | None = None,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]]]:
    """The map's moves as curation rules, run by af.map.curate.apply_moves (which flags a refused
    move on the figure and carries on). A rule that targets a legend row the scheme lacks is a
    build error: it was written against another scheme."""
    rules = []
    for m in cfg.moves:
        row = next((r for r in scheme.rows if r.legend == m.target_legend), None)
        if row is None:
            raise BuildError(
                f"{cfg.folder}: move {m.name!r} targets unknown legend row {m.target_legend!r}"
            )
        rules.append(
            MoveOverride(m.name, m.reason, m.decided.isoformat(), m.load_movers(), scheme.name,
                         row.colour, m.max_stress_rise, m.max_from_target, m.min_target_points)
        )  # fmt: skip
    out = curate_moves(
        rules, layout, mover_designations(chart), painted, stress_before=stress(layout),
        relax=relax, region_rows=picker.rows_for("move", cfg.moves) if picker else None,
    )  # fmt: skip
    return out.layout, out.flags, out.reports


@dataclass(frozen=True)
class PendingMoveTo:
    """A move_to that has been applied, waiting for the map's final layout to be measured in the
    frame its target was stated in (check_moves_to)."""

    config: MoveToConfig
    result: MoveToResult
    movers: tuple[str, ...]
    requested: np.ndarray  # shipped: reference_round's DRAWN positions; [x, y]: this map's drawn
    placement_rmsd: float  # the fit that carried the targets into the raw layout
    placement_common: int
    frame: str  # which frame requested/achieved are in
    # shipped only: the reference's drawn layout and the (row here, row there) pairs, movers
    # excluded, to refit the final layout onto; and what was fitted to
    reference_drawn: np.ndarray | None = None
    reference_pairs: NDArray[np.intp] | None = None
    reference_record: dict[str, str] | None = None


def _shipped_reference(
    chart: Chart, m: MoveToConfig, folder: str, scheme_name: str, at: str
) -> tuple[np.ndarray, NDArray[np.intp], dict[str, str]]:
    """The reference round's drawn map, the drawn common points with it, and the record of what
    was read. Missing folder, missing styled.ace: BuildError (design rule 4)."""
    assert m.reference_round is not None
    if not m.reference_round.is_dir():
        raise BuildError(f"{at}: reference_round {m.reference_round} is not a directory")
    styled = m.reference_round / folder / "styled.ace"
    if not styled.is_file():
        raise BuildError(f"{at}: reference_round has no {folder}/styled.ace ({styled})")
    ref = read_chart(styled)
    pairs, drawn = common_points(chart, ref, scheme_name)
    record = {
        "round": m.reference_round.name,
        "path": str(styled),
        "sha256": content_hash(styled),
    }
    return from_y_down(ref.projections[0].transformed_layout()), drawn_pairs(pairs, drawn), record


def _refit(
    layout: np.ndarray, reference_drawn: np.ndarray, pairs: NDArray[np.intp], at: str, need: int
) -> Orientation:
    try:
        return orient(layout, reference_drawn, pairs, reference=at, min_common=need)
    except OrientationError as exc:
        raise BuildError(f"{at}: {exc}") from exc


def apply_moves_to(
    chart: Chart,
    layout: np.ndarray,
    cfg: MapConfig,
    config: MapsConfig,
    relax: Any,
    stress: Any,
    picker: RegionPicker | None = None,
) -> tuple[np.ndarray, list[PendingMoveTo]]:
    """Run the map's moves_to in order (after moves, before blocks).

    Each target is carried into the raw layout by a rigid fit that leaves this move's movers
    out, so they do not steer the fit that places them:

    * "shipped": a fit of this map onto ``reference_round``'s drawn map over the points both
      draw. That round need not be the one the build orients to (Q354 Q1').
    * [x, y]: the map's own orientation (orientation_for: the same previous round and rotations),
      computed without the movers. The final orientation is made later, unchanged.

    check_moves_to measures the result in the same frame after every other step.

    Unlike moves and blocks, which flag a refusal on the figure and carry on, every failure here
    is a BuildError (00-v21, Q354 plan Q2). This form exists to put a point somewhere specific,
    so a refused or empty move means the figure is not the one that was decided.
    """
    if not cfg.moves_to:
        return layout, []
    where = cfg.folder
    need = config.defaults.min_common_points
    placed: list[dict[str, Any]] = []

    def targets_for(k: int, rows: Sequence[int], layout: np.ndarray) -> np.ndarray:
        m = cfg.moves_to[k]
        at = f"{where}: move_to {m.name!r}"
        movers = m.load_movers()
        extra: dict[str, Any] = {}
        if m.target == TARGET_SHIPPED:
            ref_drawn, ref_pairs, record = _shipped_reference(chart, m, where, cfg.clade_scheme, at)
            there = {int(i): int(j) for i, j in ref_pairs}
            if missing := [w for w, r in zip(movers, rows, strict=True) if r not in there]:
                raise BuildError(
                    f"{at}: mover {missing[0]!r} is not drawn, once, on {record['round']}'s map"
                )
            requested = ref_drawn[[there[r] for r in rows]]
            if not np.isfinite(requested).all():
                raise BuildError(f"{at}: a mover has no position on {record['round']}'s map")
            without = ref_pairs[~np.isin(ref_pairs[:, 0], rows)]
            fit = _refit(layout, ref_drawn, without, at, need).fit
            matrix, translation, rmsd, common = fit.matrix, fit.translation, fit.rmsd, fit.n_common
            frame = f"{record['round']} drawn"
            extra = dict(
                reference_drawn=ref_drawn, reference_pairs=without, reference_record=record
            )
        else:
            assert isinstance(m.target, tuple)
            check_frame(at, cfg, config, m.reference, m.frame_rotations, "an [x, y] target")
            found: Orientation | None
            if m.region is not None:
                assert picker is not None
                found = picker.frame(at, m.region)  # the fit its region was read in, not a refit
            else:
                found = orientation_for(chart, layout, cfg, config, cfg.clade_scheme, exclude=rows)
            assert found is not None  # a previous round exists, checked above
            ori = found
            requested = np.tile(np.asarray(m.target, dtype=float), (len(rows), 1))
            matrix, translation = ori.matrix, ori.translation
            rmsd, common, frame = ori.fit.rmsd, ori.fit.n_common, "this map drawn"
        placed.append(dict(requested=requested, placement_rmsd=rmsd, placement_common=common,
                           frame=frame, **extra))  # fmt: skip
        return (requested - translation) @ matrix.T  # orthogonal: the inverse is the transpose

    rules = [
        MoveToOverride(m.name, m.reason, m.decided.isoformat(), tuple(m.load_movers()),
                       m.max_stress_rise, m.max_from_target, m.relax)
        for m in cfg.moves_to
    ]  # fmt: skip
    designations = point_designations(chart)
    try:
        layout, results = curate_moves_to(
            rules,
            layout,
            designations,
            targets_for=targets_for,
            stress=stress,
            relax=relax,
            n_antigens=chart.n_antigens,
            moved_by_moves={d for m in cfg.moves for d in m.load_movers()},
            region_rows=picker.rows_for("move_to", cfg.moves_to) if picker else None,
        )
    except CurationError as exc:
        raise BuildError(f"{where}: {str(exc).split('; layout left')[0]}") from exc
    pending = [
        PendingMoveTo(m, r, tuple(designations[i] for i in r.rows), **p)
        for m, r, p in zip(cfg.moves_to, results, placed, strict=True)
    ]
    return layout, pending


def check_moves_to(
    pending: Sequence[PendingMoveTo],
    layout: np.ndarray,
    ori: Orientation | None,
    folder: str,
    min_common: int,
) -> list[dict[str, Any]]:
    """Measure every applied move_to in its target's frame, from the map's FINAL layout, and
    record it (design rule 9).

    from_target_final is the distance between where the mover finally sits and where it was asked
    to be. For a shipped target, that is after refitting the final layout onto the reference's
    drawn map, movers left out. For an [x, y] target, it is through the map's final orientation,
    rotations included, which is where it is drawn. It is checked against the same
    max_from_target as the relative distance (apply_move_to), because blocks, or the final
    orientation, which keeps the movers in it, can still pull a mover off.
    """
    out = []
    for p in pending:
        at = f"{folder}: move_to {p.config.name!r}"
        if p.reference_drawn is not None:
            assert p.reference_pairs is not None
            final = _refit(layout, p.reference_drawn, p.reference_pairs, at, min_common).fit
            m, t, final_rmsd, final_common = (
                final.matrix,
                final.translation,
                final.rmsd,
                final.n_common,
            )
        else:
            if ori is None:  # cannot happen: an [x, y] move_to needs the previous round
                raise BuildError(f"{at}: no final orientation")
            m, t, final_rmsd, final_common = (
                ori.matrix,
                ori.translation,
                ori.fit.rmsd,
                ori.fit.n_common,
            )
        achieved = layout[list(p.result.rows)] @ m + t
        from_target = np.linalg.norm(achieved - p.requested, axis=1)
        if (worst := float(from_target.max())) > p.config.max_from_target:
            k = int(np.argmax(from_target))
            raise BuildError(
                f"{at}: mover {p.movers[k]!r} ends {worst:.3f} from its target in the final "
                f"layout (cap {p.config.max_from_target}; relative to the rest it is "
                f"{p.result.relative_from_target[k]:.3f})"
            )
        r = p.result
        rise = r.stress_after - r.stress_before
        shipped = p.config.target == TARGET_SHIPPED
        out.append(
            {
                "override": p.config.name,
                "reason": p.config.reason,
                "decided": p.config.decided.isoformat(),
                "applied": True,
                "target": p.config.target if shipped else list(p.config.target),
                "reference": p.reference_record if shipped else p.config.reference,
                "relax": p.config.relax,
                "movers": len(p.movers),
                # by kind, because a move_to may now name sera as well as antigens (Q477)
                "movers_by_kind": dict(Counter(r.mover_kinds)) or None,
                "stress_before": round(float(r.stress_before), 4),
                "stress_after": round(float(r.stress_after), 4),
                "stress_rise": round(float(rise), 4),
                "stress_rise_pct": round(100 * float(rise) / float(r.stress_before), 4)
                if r.stress_before
                else None,
                # the frame every relative distance is in: the rest of the map, aligned
                "rest_alignment": {
                    "rmsd": round(r.rest_fit_rmsd, 4),
                    "det": round(r.rest_fit_det, 4),
                    "largest_other_move": round(r.largest_other_move, 4),
                },
                # requested/achieved are in this frame: the one the target was stated in
                "frame": p.frame,
                "fit": {
                    "placement_rmsd": round(p.placement_rmsd, 4),
                    "placement_common": p.placement_common,
                    "final_rmsd": round(float(final_rmsd), 4),
                    "final_common": final_common,
                },
                "per_mover": [
                    {
                        "designation": p.movers[k],
                        "requested": [round(float(v), 4) for v in p.requested[k]],
                        "achieved": [round(float(v), 4) for v in achieved[k]],
                        "moved_relative": round(r.relative_moved[k], 4),
                        "from_target_relative": round(r.relative_from_target[k], 4),
                        "from_target_final": round(float(from_target[k]), 4),
                    }
                    for k in range(len(p.movers))
                ],
                "checks": [c.fields() for c in r.checks]
                + [
                    {
                        "guard": "from_target_final",
                        "measured": round(worst, 4),
                        "limit": p.config.max_from_target,
                        "bound": "max",
                    }
                ],
            }
        )
    return out


@dataclass(frozen=True)
class HideResult:
    """What the hide rules did: the hidden antigens, and a report per rule for the provenance.

    ``reports`` is what a reader needs to believe the hides without rerunning them (design rule
    9): how many points each rule tested, hid, and could not judge, and for a sequence hide with
    a list, how the two agreed.
    """

    hidden: dict[int, str]
    reports: list[dict[str, Any]]


def hidden_by_rules(
    chart: Chart, cfg: MapConfig, sequences: ChartSequences | None = None
) -> dict[int, str]:
    """The hidden antigens alone; :func:`apply_hides` also returns the counts."""
    return apply_hides(chart, cfg, sequences).hidden


def apply_hides(
    chart: Chart, cfg: MapConfig, sequences: ChartSequences | None = None
) -> HideResult:
    """Hides by sequence and by name. Every listed designation must match, or the build fails:
    a hide list that silently stops matching is how the old index-based hides went wrong.

    A rule with ``substitutions`` hides by SEQUENCE (Sarah, Q488, 7 December 2026: "af should
    hide by sequence"), reading the same join the colours come from, so a map that is not
    store-coloured cannot carry one. Its ``no_sequence`` setting decides the points af has no
    sequence for, because a predicate alone draws viruses a transcribed list hides, and on some
    charts af resolves a sequence for a fifth of the antigens (:class:`HideConfig`).
    """
    hidden: dict[int, str] = {}
    reports: list[dict[str, Any]] = []
    by_designation: dict[str, list[int]] = {}
    for i, a in enumerate(chart.antigens):
        by_designation.setdefault(designation(a), []).append(i)
    by_preparation: dict[tuple[str, str], list[int]] = {}
    for i, a in enumerate(chart.antigens):
        by_preparation.setdefault((designation(a), a.passage), []).append(i)
    for rule in cfg.hides:
        try:
            wanted, preparations = rule.load(), rule.load_preparations()
            subs = rule.load_substitutions()
        except ValueError as exc:
            raise BuildError(f"{cfg.folder}: {exc}") from exc
        report: dict[str, Any] = {
            "name": rule.name,
            "reason": rule.reason,
            "decided": rule.decided.isoformat(),
            "count": len(wanted),
        }
        unsequenced: list[int] = []
        if subs:
            report.update(_hide_by_sequence(chart, cfg, rule, subs, sequences, hidden, unsequenced))
        by_sequence = bool(subs)
        # With a predicate, the list speaks only for the points af has no sequence for; the
        # config said so (no_sequence = "designations"), and a list entry on a sequenced point is
        # counted as confirming or contradicting the predicate, never silently applied.
        listed_rows = set(unsequenced) if by_sequence else None
        missing = [d for d in wanted if d not in by_designation]
        if missing:
            raise BuildError(
                f"{cfg.folder}: hide {rule.name!r} lists {len(missing)} designation(s) that match "
                f"no antigen, e.g. {missing[0]!r}"
            )
        confirmed = contradicted = from_list = 0
        for d in wanted:
            for i in by_designation[d]:
                if listed_rows is None or i in listed_rows:
                    hidden[i] = rule.name
                    from_list += 1
                elif hidden.get(i) == rule.name:
                    confirmed += 1
                else:
                    contradicted += 1
        # one named preparation, one antigen: a selector that matches none, or several it cannot
        # tell apart, is an error, so it can neither rot nor silently take a twin with it
        for prep in preparations:
            rows = by_preparation.get((prep.designation, prep.passage), [])
            if len(rows) != 1:
                raise BuildError(
                    f"{cfg.folder}: hide {rule.name!r} names preparation {prep.designation!r} "
                    f"passage {prep.passage!r}, which matches {len(rows)} antigens; it must "
                    "match exactly one"
                )
            if listed_rows is None or rows[0] in listed_rows:
                hidden[rows[0]] = rule.name
                from_list += 1
            elif hidden.get(rows[0]) == rule.name:
                confirmed += 1
            else:
                contradicted += 1
        if by_sequence:
            report.update(
                {"hidden_from_list": from_list, "list_confirmed": confirmed,
                 "list_contradicted": contradicted}
            )  # fmt: skip
            if contradicted:
                # Unprecedented where it has been measured (957 names at TC1, 339 on another
                # folder, no disagreement), so it is an error rather than a line in a report: the
                # list and the sequences disagree about a virus af can see, and a person must say
                # which is right.
                raise BuildError(
                    f"{cfg.folder}: hide {rule.name!r}: {contradicted} listed designation(s) are "
                    "NOT hidden by the substitutions, on points af has a sequence for; the list "
                    "and the sequence join disagree"
                )
        reports.append(report)
    return HideResult(hidden, reports)


def _hide_by_sequence(
    chart: Chart,
    cfg: MapConfig,
    rule: HideConfig,
    subs: tuple[tuple[int, str], ...],
    sequences: ChartSequences | None,
    hidden: dict[int, str],
    unsequenced: list[int],
) -> dict[str, Any]:
    """Apply one rule's substitutions, filling ``hidden`` and ``unsequenced``; the counts.

    The predicate is read through :meth:`ChartSequences.residues_at`, the one join the map's
    colours come through, so a point hidden here is the point the map painted. A position is
    answered only where every source agrees (02's rule): a point whose rows refused a name tie
    still answers when its candidate records carry the same residue, which is 143 of 143 ties at
    position 159 over the December folders, and the only route Sarah's "fix the missing
    sequences" leaves that chooses no record. Where they differ, or where a protein does not
    reach the position, the point is counted apart and left drawn: a predicate no one can answer
    must not hide a point on no evidence.
    """
    if sequences is None:
        raise BuildError(
            f"{cfg.folder}: hide {rule.name!r} hides by sequence, which needs the sequence join "
            "the colours come from; this map has no store colouring"
        )
    if len(sequences.antigens) != chart.n_antigens:
        raise BuildError(
            f"{cfg.folder}: hide {rule.name!r}: the sequence join has "
            f"{len(sequences.antigens)} antigens, the chart {chart.n_antigens}"
        )
    positions = tuple(pos for pos, _ in subs)
    tested = matched = disputed = short = on_candidates = 0
    for i, residues in enumerate(sequences.residues_at(positions)):
        if residues is None:
            unsequenced.append(i)
            continue
        if not residues.answers(positions):
            # One point, one count: a point unanswered for both reasons is counted under the
            # disagreement, which is the one a person has to settle.
            if any(pos in residues.disputed for pos in positions):
                disputed += 1
            else:
                short += 1
            continue
        tested += 1
        if residues.candidates > 1:
            on_candidates += 1
        if all(residues.at[pos] == want for pos, want in subs):
            hidden[i] = rule.name
            matched += 1
    if rule.no_sequence == "error" and unsequenced:
        raise BuildError(
            f"{cfg.folder}: hide {rule.name!r} hides by sequence and af has no sequence for "
            f"{len(unsequenced)} antigen(s) of {chart.n_antigens}; the rule says "
            'no_sequence = "error". Give the rule a list and no_sequence = "designations", or '
            'say "keep" to draw them'
        )
    return {
        "substitutions": list(rule.substitutions),
        "numbering": sequences.numbering,
        "no_sequence": rule.no_sequence,
        "tested": tested,
        "hidden_by_sequence": matched,
        "judged_on_agreeing_candidates": on_candidates,
        "no_sequence_points": len(unsequenced),
        "sequence_disputed": disputed,
        "sequence_too_short": short,
    }


def recorded_orientation(chart: Chart, cfg: MapConfig) -> Orientation:
    """The map drawn as its own chart records it (orientation_reference "recorded").

    For a round's final chart the stored transformation is the round's hand orientation, so it
    is replayed, not fitted. A named rotation was decided against a fitted reference and cannot
    be stacked on a recorded one, so it is refused. The angle and handedness are recorded, and
    the comparison then reads rotation and reflection as unmeasured: the reference was drawn in
    the same recorded orientation, so comparing them would test the copy against its source.
    """
    if cfg.rotations:
        raise BuildError(
            f"{cfg.folder}: rotation {cfg.rotations[0].name!r} cannot apply on top of the "
            'orientation the chart records (orientation_reference "recorded")'
        )
    t = chart.projections[0].transformation
    if t is None:
        # An af-built chart (a chain's) stores no transformation, and "recorded" would then
        # silently mean "as the optimiser left it", not the round's hand orientation the setting
        # promises (07-chains; 00-v35, 6 Dec 2026: raise, rule 4). Measured on 6 Dec: no config
        # in use draws such a chart with "recorded".
        raise BuildError(
            f'{cfg.folder}: orientation_reference "recorded" needs a chart that records an '
            "orientation, and this chart stores no transformation (an af-built chart never does);"
            " orient it to the previous round instead"
        )
    det = float(np.linalg.det(t))
    try:
        return recorded(
            t,
            f"{cfg.folder}: recorded in its chart",
            {"transformation": [float(v) for v in np.ravel(t)],
             "transformation_det": round(det, 6),
             "drawn_as": "layout @ t, y down (as ae and kateri draw it), shown y up"},
        )  # fmt: skip
    except OrientationError as exc:
        raise BuildError(str(exc)) from exc


def orientation_for(
    chart: Chart,
    layout: np.ndarray,
    cfg: MapConfig,
    config: MapsConfig,
    scheme_name: str,
    exclude: Sequence[int] = (),
) -> Orientation | None:
    """Fit to the previous round's map, over the points that map actually DREW.

    A hand rotation turns the map from where the fit to ITS reference leaves it, so it is refused
    against any other reference, which may already carry the turn (M2's B/Vic map drew turned
    132° when one was carried to a round oriented on the map that held it), and refused when
    there is no reference at all, where it would silently not be applied.

    ``exclude`` (rows of this chart) leaves points out of the fit: a move_to carries its targets
    with a fit that the movers themselves must not steer (apply_moves_to). Empty for the map's
    own orientation, which is unchanged by it."""
    if config.defaults.orientation_reference == RECORDED:
        return recorded_orientation(chart, cfg)
    previous = (
        None
        if config.defaults.previous_round is None
        else config.defaults.previous_round / cfg.folder / "styled.ace"
    )
    if previous is None or not previous.is_file():
        if cfg.rotations:
            raise BuildError(
                f"{cfg.folder}: rotation {cfg.rotations[0].name!r} needs the previous round it was "
                f"decided against ({cfg.rotations[0].reference}), but this build orients to none"
            )
        return None
    round_name = previous.parent.parent.name
    for r in cfg.rotations:
        if r.reference != round_name:
            raise BuildError(
                f"{cfg.folder}: rotation {r.name!r} was decided against {r.reference}, but this "
                f"build orients to {round_name}, which may already carry it: re-decide it against "
                f"{round_name} or drop it"
            )
    prev = read_chart(previous)
    pairs, prev_drawn = common_points(chart, prev, scheme_name)
    if len(exclude):
        pairs = pairs[~np.isin(pairs[:, 0], np.asarray(exclude, dtype=np.intp))]
    overrides = tuple(
        RotationOverride(r.name, r.degrees, r.reason, r.decided.isoformat(), r.reflect, r.reference)
        for r in cfg.rotations
    )
    # The previous round's map is an ae round's styled.ace, which kateri drew with y DOWN. Fit to
    # it as it was DRAWN, so this round's map looks like last round's rather than mirrored (Q105).
    return orient(
        layout,
        from_y_down(prev.projections[0].transformed_layout()),
        drawn_pairs(pairs, prev_drawn),
        reference=f"{cfg.folder} previous round ({previous.parent.parent.name})",
        min_common=config.defaults.min_common_points,
        overrides=overrides,
    )


def common_points(chart: Chart, other: Chart, scheme_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Points that are the same virus or serum in both charts, and which of `other`'s are drawn."""

    def key(p: Any, kind: str) -> tuple:
        return (kind, p.name, p.reassortant, p.annotations, getattr(p, "serum_id", ""), p.passage)

    mine = [key(a, "a") for a in chart.antigens] + [key(s, "s") for s in chart.sera]
    theirs = [key(a, "a") for a in other.antigens] + [key(s, "s") for s in other.sera]
    from collections import Counter

    cm, ct = Counter(mine), Counter(theirs)
    index = {k: i for i, k in enumerate(theirs) if ct[k] == 1}
    pairs = np.array(
        [(i, index[k]) for i, k in enumerate(mine) if cm[k] == 1 and k in index], dtype=np.intp
    )
    if len(pairs) == 0:
        pairs = np.empty((0, 2), dtype=np.intp)
    drawn = np.ones(other.n_points, dtype=np.bool_)
    hidden = _hidden_in_style(other, scheme_name)
    # A reference chart's index hides can point past its own end: the shipped rounds select by
    # antigen index, and an index list written one round is applied to the next chart unchanged
    # (the failure af removes by never selecting on index). Out-of-range entries are ignored here
    # rather than crashing, because this is only deciding which points steer an orientation fit.
    inside = [i for i in hidden if 0 <= i < other.n_points]
    drawn[inside] = False
    return pairs, drawn


def _hidden_in_style(chart: Chart, scheme_name: str) -> set[int]:
    """Points a chart's own style hides (`"-": true` modifiers), so they do not steer the fit."""
    styles = chart.extra.get("R") or {}
    hidden: set[int] = set()
    seen: set[str] = set()

    def walk(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        style = styles.get(name)
        if not style:
            return
        for m in style.get("A", ()):
            if "R" in m:
                walk(m["R"])
            elif m.get("-") is True:
                sel = m.get("T") or {}
                if "!i" in sel:
                    hidden.add(int(sel["!i"]))

    walk(scheme_name)
    return hidden


def _stand_in_colours(
    chart: Chart, cfg: MapConfig, inputs: dict[str, Any]
) -> tuple[ColourScheme, list[frozenset[str]]]:
    """Bring-up colours: the rows and clade labels a chart already carries, painted in row order.

    Replaced by the store colouring (``[colouring] source = "store"``).
    """
    scheme_chart = read_chart(cfg.scheme_stand_in) if cfg.scheme_stand_in else chart
    scheme = scheme_from_chart(scheme_chart, cfg.clade_scheme)
    if cfg.scheme_stand_in:
        inputs["colour_scheme_chart"] = {
            "path": str(cfg.scheme_stand_in),
            "sha256": content_hash(cfg.scheme_stand_in),
            "note": "STAND-IN: colour rows AND clade labels, until clade assignment is wired in",
        }
    # Clade labels come from the same chart as the colour rows: a chart written before the round's
    # clade step carries neither.
    labels_of = _labels_by_designation(scheme_chart) if cfg.scheme_stand_in else None
    # Resolved ONCE, for every antigen, and used for both the colours and the points. Computing
    # it in two places is how the substitution-qualified clades ("K 96R") were lost from the
    # points while the colours still had them: one call site was updated and the other was not.
    labels = [
        clade_labels(a) if labels_of is None else labels_of.get(designation(a), frozenset())
        for a in chart.antigens
    ]
    return scheme, labels


def _vaccine_layer(styles: dict[str, Any], scheme_name: str, folder: str) -> tuple[str, list[Any]]:
    """The one ``-vaccines*`` style the map's named scheme composes (ae draws it last)."""
    style = styles.get(scheme_name)
    if not isinstance(style, dict):
        raise BuildError(f"{folder}: vaccine_layer_fills: the chart has no style {scheme_name!r}")
    refs = [
        m["R"]
        for m in style.get("A", ())
        if isinstance(m, dict) and set(m) == {"R"} and str(m["R"]).startswith("-vaccines")
    ]
    if len(refs) != 1:
        raise BuildError(
            f"{folder}: vaccine_layer_fills: style {scheme_name!r} composes {len(refs)} vaccine"
            " layers; expected exactly one"
        )
    layer = styles.get(refs[0])
    if not isinstance(layer, dict):
        raise BuildError(f"{folder}: vaccine_layer_fills: the chart has no style {refs[0]!r}")
    return refs[0], list(layer.get("A", ()))


def layer_identity(a: Any) -> str:
    """A preparation exactly as a style entry names it: the designation WITH the passage's date.

    Why not :func:`designation`: it strips the date, and several preparations of one virus can
    differ only in that date. ae's vaccine layer names ONE of them by index, so carrying the
    entry by designation would paint the others with the vaccine's fill too.
    """
    return " ".join(p for p in (a.name, a.reassortant, *a.annotations, a.passage) if p)


def vaccine_layer_fills(
    scheme_chart: Chart,
    chart: Chart,
    scheme: ColourScheme,
    labels: list[frozenset[str]],
    cfg: MapConfig,
) -> tuple[dict[str, Any], dict[int, str]]:
    """Paint each antigen the scheme chart's vaccine layer fills explicitly as the scheme row of
    that fill: ``labels`` are changed in place to that row's, so dot, legend and I7 agree.

    Why: ae draws the vaccine layer after the clade rows, so a vaccine's drawn colour is the
    layer's fill wherever the layer sets one, whatever its clade labels select. A layer entry
    names its antigen by index in the chart that carries the style; it is carried to the layout
    chart by :func:`layer_identity` (the preparation itself, passage date included), so another
    preparation of the same virus keeps its own colour.

    A fill that is the colour of NO scheme row is drawn as it is, with no legend row, as ae
    draws it: returned as ``{antigen index: fill}`` for the points, its labels left unchanged
    (they still count in the legend as they did). Exact (design rule 1): a fill two rows share,
    an antigen the layout chart lacks, or one preparation given two fills is an error. Only
    explicit fills by antigen are read; other layer entries (the marker size, outline and label
    of every vaccine) are af's own vaccine marks.
    """
    layer_name, entries = _vaccine_layer(
        scheme_chart.extra.get("R") or {}, cfg.clade_scheme, cfg.folder
    )
    rows_by_colour: dict[str, list[ColourRow]] = {}
    for row in scheme.rows:
        rows_by_colour.setdefault(row.colour.lower(), []).append(row)
    fills: dict[str, str] = {}
    for m in entries:
        select = m.get("T") if isinstance(m, dict) else None
        if not isinstance(select, dict) or set(select) != {"!i"} or "F" not in m:
            continue
        index, fill = select["!i"], str(m["F"]).lower()
        if not isinstance(index, int) or not 0 <= index < scheme_chart.n_antigens:
            raise BuildError(f"{cfg.folder}: {layer_name}: antigen index {index!r} out of range")
        key = layer_identity(scheme_chart.antigens[index])
        if fills.setdefault(key, fill) != fill:
            raise BuildError(f"{cfg.folder}: {layer_name}: one preparation given two fills")
    by_key: dict[str, list[int]] = {}
    for i, a in enumerate(chart.antigens):
        by_key.setdefault(layer_identity(a), []).append(i)
    changed, agreed = [], 0
    as_is: dict[int, str] = {}
    for key, fill in fills.items():
        rows = rows_by_colour.get(fill, [])
        if len(rows) > 1:
            raise BuildError(
                f"{cfg.folder}: {layer_name}: fill {fill} is the colour of {len(rows)} rows of"
                f" scheme {scheme.name!r}; expected at most one"
            )
        if key not in by_key:
            raise BuildError(f"{cfg.folder}: {layer_name}: an antigen the layout chart lacks")
        if not rows:
            for i in by_key[key]:
                as_is[i] = fill
            continue
        row = rows[0]
        for i in by_key[key]:
            before = scheme.paint(labels[i])
            if before == row:
                agreed += 1
                continue
            labels[i] = row.labels
            changed.append(
                {"antigen": f"ag{i}", "from": before.legend if before else None, "to": row.legend}
            )
    record = {
        "layer": layer_name,
        "fills": len(fills),
        "agreed": agreed,
        "changed": changed,
        "count": len(changed),
    }
    if as_is:  # only when there are any, so a map without one records what it always did
        record["drawn_as_is"] = [{"antigen": f"ag{i}", "fill": f} for i, f in sorted(as_is.items())]
    return record, as_is


# ---------------------------------------------------------------- one map


@dataclass(frozen=True)
class MapResult:
    folder: str
    figures: tuple[Path, ...]
    flags: tuple[str, ...]
    seconds: float
    # Antigens of a lineage other than the map's, by code: drawn, and counted in the build's own
    # report so nobody has to open a figure to learn of them.
    lineage_minority: dict[str, int] = field(default_factory=dict)
    # Sera on the chart that are not ferret (species or marker): drawn, reported, counted here.
    non_ferret_sera: int = 0
    # Sentences for antigens left unpainted by clade evidence (af.geo.colours.unpainted_warning)
    # or by a clade the scheme lacks (scheme_gap_warning), also in each figure's decisions
    # (unpainted_clades) or provenance (clades_not_in_scheme); printed in the build log.
    warnings: tuple[str, ...] = ()
    # What an addendum draws from the map (af.map.addenda); kept only when addenda are built.
    page: MapPage | None = None
    # The map's clades-not-in-scheme record (scheme_gap_clades), zero included, its counter printed
    # in the build log; None for a stand-in chart, which measures none.
    scheme_gaps: dict[str, Any] | None = None


def build_map(
    cfg: MapConfig,
    config: MapsConfig,
    *,
    store: Store | None,
    out_root: Path,
    vaccine_table: Mapping[str, Sequence[Any]] | Sequence[Any],
    vaccine_defaults: dict[str, tuple[VaccineDisable, ...]],
    created: dt.datetime,
    colours: StoreColours | None = None,
    sera_markers: list[Marker] | None = None,
    guard: ReadGuard | None = None,
    fonts: FigureFonts | None = None,
    abbreviations: LabelAbbreviations | None = None,
    keep_page: bool = False,
    launch: Mapping[str, Any] | None = None,
) -> MapResult:
    """Build every window of one map. Raises :class:`BuildError` with the folder named.

    ``keep_page`` keeps what the map's addenda draw from it (:class:`af.map.addenda.MapPage`).

    ``colours`` is the run's store colouring when the round's ``[colouring] source`` is
    "store"; without it the map is painted from its stand-in chart, as in bring-up.
    ``sera_markers`` (the non-ferret markers) make the map report any serum that is not ferret
    (Sarah, 1 Oct: ferret sera only). What it then does is the map's ``non_ferret_sera``
    (af.chart.sera, Sarah Q463): ``report`` counts it in the map's record and builds anyway, which
    is what a chart pinned to reproduce an AD map needs; ``refuse`` raises
    :class:`af.chart.sera.SeraPolicyError`, which is what af's own charts need, because the chains
    exclude these sera at table read and one arriving here means that did not happen. Neither
    value drops a serum from a chart: the map's column bases are already set by this point, so
    excluding is the chains' job, not the build's.
    """
    started = time.monotonic()
    inputs: dict[str, Any] = {}
    stand_in: dict[str, str] = {}
    store_refs: list[dict[str, str]] = []
    if cfg.chain:
        if store is None:
            raise BuildError(f"{cfg.folder}: chain configured but no --store given")
        until = cfg.chain_until
        chart, ref, ace = chain_chart(store, cfg.chain, until.table if until else None)
        store_refs.append(ref.to_json())
        inputs["chain"] = {**ref.to_json(), "sha256": content_hash(ace)}
        if until is not None:
            inputs["chain"]["until_table"] = until.table
    elif cfg.pinned is not None:
        # A chart named in the round's pin table: checked again here, as the config was, since
        # the file could have changed in between (design rule 3). Recorded as an input with its
        # pin, and not as a stand-in: the report does not count it as a placeholder.
        try:
            verify_pin(cfg.pinned)
        except PinError as exc:
            raise BuildError(str(exc)) from exc
        chart = read_chart(cfg.pinned.path)
        inputs["chart"] = {**cfg.pinned.to_json(), "sha256": content_hash(cfg.pinned.path)}
    else:
        assert cfg.layout_stand_in is not None
        chart = read_chart(cfg.layout_stand_in)
        inputs["chart"] = {
            "path": str(cfg.layout_stand_in),
            "sha256": content_hash(cfg.layout_stand_in),
        }
        stand_in["layout"] = str(cfg.layout_stand_in)

    if not chart.projections:
        raise BuildError(f"{cfg.folder}: chart has no projection to draw")
    sequenced: list[bool]
    layer_fills: dict[str, Any] | None = None
    fills_as_is: dict[int, str] = {}  # vaccine-layer fills no scheme row has, drawn as they are
    if colours is not None:
        try:
            coloured = colours.for_chart(chart, cfg.clade_scheme)
        except (MapColouringError, ValueError) as exc:
            raise BuildError(f"{cfg.folder}: {exc}") from exc
        scheme = coloured.scheme
        labels = list(coloured.labels)
        dots: Sequence[DotStyle] = coloured.styles
        sequenced = list(coloured.sequenced)
        sequences: Sequence[SequenceLink] | None = coloured.sequences
        store_refs.extend(colours.store_refs(coloured.provenance["datasets"]))
        colour_note: dict[str, Any] = coloured.provenance
    else:
        dots = ()
        scheme, labels = _stand_in_colours(chart, cfg, inputs)
        if config.colouring.vaccine_layer_fills:
            layer_fills, fills_as_is = vaccine_layer_fills(
                read_chart(cfg.scheme_stand_in) if cfg.scheme_stand_in else chart,
                chart, scheme, labels, cfg,
            )  # fmt: skip
        sequenced = [bool(a.extra.get("A")) for a in chart.antigens]
        sequences = None  # no join: a stand-in chart's own rows colour it
        colour_note = {
            "source": "stand-in",
            "note": "STAND-IN: the chart's own rows, until user colour schemes are wired in",
        }

    inputs["colour_scheme"] = {
        "name": scheme.name,
        "sha256": hashlib.sha256(
            json.dumps([[r.legend, r.colour, sorted(r.labels)] for r in scheme.rows]).encode()
        ).hexdigest(),
        **colour_note,
    }
    layout = chart.projections[0].layout.copy()
    painted = [
        (lambda row: row.colour if row else None)(scheme.paint(labels[i]))
        for i in range(chart.n_antigens)
    ]
    # What was DECIDED about this map, as opposed to what it was built from: these carry reasons,
    # not content hashes, so they are not inputs.
    decisions: dict[str, Any] = {}
    if layer_fills is not None:
        decisions["vaccine_layer_fills"] = layer_fills
    non_ferret_count = 0
    if sera_markers is not None:
        sera = non_ferret(chart, sera_markers)
        non_ferret_count = len(sera.non_ferret)
        policy = config.non_ferret_policy(cfg)
        decisions["sera"] = {
            "rule": FERRET_ONLY,
            "policy": policy,
            **sera.to_json(),
            "verification": sera.verification(),
        }
        # Before the figures are drawn, so a refusing map writes nothing (design rule 3).
        sera.enforce(policy, f"map {cfg.folder!r}")
    if minority := lineage_minority(chart, chart_subtype(chart)):
        decisions["lineage_minority"] = minority
    if cfg.chain_until is not None:
        decisions["chain_until"] = {
            "table": cfg.chain_until.table,
            "reason": cfg.chain_until.reason,
            "decided": cfg.chain_until.decided.isoformat(),
        }
    projection = chart.projections[0]
    for cb in cfg.column_bases:
        rule_cb = ColumnBaseOverride(
            cb.name, cb.reason, cb.decided.isoformat(), tuple(cb.sera), cb.value
        )
        try:
            result_cb = apply_column_base_override(chart, projection, rule_cb)
        except ColumnBaseOverrideError as exc:
            raise BuildError(f"{cfg.folder}: {exc}") from exc
        projection = result_cb.projection
        decisions.setdefault("column_bases", []).append(result_cb.report(rule_cb))
    if cfg.table_only_bases is not None:
        projection, layout, decisions["table_only_bases"] = _table_only_bases(
            chart, projection, layout, cfg.table_only_bases
        )
    # The bases this map is optimised and measured with, recorded on the sera (interface I7) so
    # the comparison can gate on them per serum: every table distance to a serum is measured from
    # its base, so two maps whose bases differ did not solve the same problem, and today the
    # difference reaches a reader only as unexplained displacement. `where` names which of the
    # three sources won (Chart.column_bases), which is what tells a forced map from a computed one.
    column_bases = [
        float(v) for v in chart.column_bases(projection.minimum_column_basis, projection)
    ]
    column_base_source = (
        "projection forced"
        if projection.forced_column_bases is not None
        else "chart forced"
        if chart.forced_column_bases is not None
        else "table"
    )

    relax, stress = relaxer_for(chart, projection=projection)
    if off_map := without_coordinates(chart, projection, layout):
        # recorded only when there are any, so a well-formed chart's provenance is unchanged
        decisions["left_off_the_map"] = {
            "why": "no coordinates, not disconnected by the chart; kept off the map by every relax",
            "points": [designation(chart.antigens[i]) if i < chart.n_antigens
                       else chart.sera[i - chart.n_antigens].designation() for i in off_map],
        }  # fmt: skip
    picker = None
    rules_all: list[MoveConfig | MoveToConfig | BlockOffsetConfig] = [
        *cfg.moves,
        *cfg.moves_to,
        *cfg.blocks,
    ]
    if any(r.region for r in rules_all):
        picker = RegionPicker(
            chart,
            cfg,
            config,
            lambda: _region_sequences(chart, cfg, colours),
            layout,
            scheme,
            painted,
        )
    layout, flags, move_reports = apply_moves(
        chart, layout, cfg, scheme, painted, relax, stress, picker
    )
    if move_reports:
        decisions["moves"] = move_reports
    refuse_unless_optional(cfg, move_reports)
    layout, moves_to = apply_moves_to(chart, layout, cfg, config, relax, stress, picker)
    for b in cfg.blocks:
        row_b = next((r for r in scheme.rows if r.legend == b.target_legend), None)
        if row_b is None and not (b.settled_against == SETTLED_AT_START and not b.target_legend):
            raise BuildError(
                f"{cfg.folder}: block {b.name!r} targets unknown legend row {b.target_legend!r}"
            )
        rule_b = BlockOffset(
            b.name,
            b.reason,
            b.decided.isoformat(),
            b.load_movers(),
            (0.0, 0.0) if b.to_position is not None else b.shift,  # replaced once selected
            "to_position" if b.to_position is not None else b.derived_from,
            scheme.name,
            row_b.colour if row_b is not None else "",
            b.max_stress_rise,
            b.settled_within,
            b.min_settled,
            b.max_other_move,
            to=b.to,
            settled_against=b.settled_against,
        )
        rows_b = None
        if b.region is not None:
            assert picker is not None
            rows_b = picker.pick("block", b.name, b.region, layout)
            rule_b = dataclasses.replace(
                rule_b, movers=tuple(picker.designations[i] for i in rows_b)
            )
            if b.to_position is not None:
                shift_b = picker.shift_to(b.name, b.region, layout, rows_b, b.to_position)
                rule_b = dataclasses.replace(
                    rule_b,
                    shift=(float(shift_b[0]), float(shift_b[1])),
                    derived_from=(
                        f"to_position {list(b.to_position)} in the {b.region.reference} drawn "
                        "frame, computed at build time"
                    ),
                )
                picker.records[-1]["to_position"] = list(b.to_position)
        try:
            result_b = apply_block_offset(
                rule_b,
                layout,
                mover_designations(chart),
                painted,
                stress_before=stress(layout),
                relax=relax,
                rows=rows_b,
            )
        except CurationError as exc:
            if not b.optional:
                raise BuildError(
                    refusal_message(cfg.folder, "block", b.name, str(exc).split(";")[0])
                ) from exc
            flags.append(str(exc).split(";")[0])
            flags.extend(near_cap_flags("block", b.name, False, exc.checks))
            decisions.setdefault("blocks", []).append(
                {
                    "override": b.name,
                    "applied": False,
                    "why": str(exc).split(";")[0],
                    **exc.fields(),
                }
            )
            continue
        layout = result_b.layout
        flags.extend(near_cap_flags("block", b.name, True, result_b.checks))
        decisions.setdefault("blocks", []).append({**result_b.report(rule_b), "applied": True})

    if picker is not None and picker.records:
        decisions["regions"] = picker.records
    hand_counts = hand_move_counts(decisions)
    if hand_counts:
        decisions["hand_move_counts"] = hand_counts
        print(f"{cfg.folder}: hand moves: " + "; ".join(
            f"{k} {c['applied']} applied, {c['refused']} refused (optional), {c['no_op']} no-op"
            for k, c in hand_counts.items()), file=sys.stderr)  # fmt: skip

    # A hide by sequence reads the same join the colours come from, so it is read once, here, and
    # only when a rule asks for it: an unused join would cost every map a store read.
    hide_sequences: ChartSequences | None = None
    if any(r.substitutions for r in cfg.hides):
        if colours is None:
            raise BuildError(
                f"{cfg.folder}: a hide by sequence needs store colouring, and this map has none"
            )
        try:
            hide_sequences = colours.for_sequences(chart)
        except (MapColouringError, ValueError) as exc:
            raise BuildError(f"{cfg.folder}: hide by sequence: {exc}") from exc
    hide_result = apply_hides(chart, cfg, hide_sequences)
    hidden = hide_result.hidden
    if cfg.hides:
        decisions["hides"] = hide_result.reports

    # The stress of the layout this map draws, recorded for the comparison against the shipped
    # map's own stress (af.report.compare.maps.stress_change). Measured after curation has moved
    # points and before the orientation, which is a rotation and a translation and so leaves
    # stress alone. Like ae's stored stress it covers every point of the chart, including those a
    # style hides, so all of the map's window pages carry the same number.
    drawn_stress = float(stress(layout))

    ori = orientation_for(chart, layout, cfg, config, cfg.clade_scheme)
    xy = layout @ ori.matrix + ori.translation if ori else layout
    if moves_to:
        decisions["moves_to"] = check_moves_to(
            moves_to, layout, ori, cfg.folder, config.defaults.min_common_points
        )
    # The map as drawn, saved as a chart before any figure, so every figure names it (Q648, Sarah:
    # "The map put in the report should be saved"): what the next round's chain starts from.
    try:
        drawn = drawn_chart(
            chart, projection, layout, ori, drawn_stress, config.defaults.drawn_frame
        )
    except DrawnChartError as exc:
        raise BuildError(f"{cfg.folder}: {exc}") from exc
    drawn_record = save_drawn_chart(drawn, out_root, cfg.folder)

    counts, latest = table_counts(chart)
    ags = [
        MapAntigen(
            i,
            a.name,
            a.passage,
            a.reassortant,
            counts[i],
            bool(np.isfinite(layout[i]).all()),
            latest[i],
        )
        for i, a in enumerate(chart.antigens)
    ]
    # Subtype defaults are chosen by the chart's OWN subtype, never guessed from the folder name:
    # folder naming is a local convention, and af must not depend on one (design rule 10).
    subtype = chart.info.get("V", "")
    disable: list[VaccineDisable] = list(vaccine_defaults.get(subtype, ()))
    n_defaults = len(disable)
    if vaccine_defaults and subtype not in vaccine_defaults:
        decisions["vaccine_defaults"] = f"no subtype defaults for {subtype!r}"
    for d in cfg.vaccine_disable:
        disable.append(
            VaccineDisable(d.name, _passage(d.passage), d.reason, d.optional, _iso(d.decided))
        )
    choose = [
        VaccineChoice(
            c.name, _class(c.passage_class), c.passage, c.reason, c.optional, _iso(c.decided)
        )
        for c in cfg.vaccine_choose
    ]
    if config.vaccine_marks_from is not None:
        # Track V and V2: the marks the shipped map drew, from its styled chart (Q644); the
        # loader refuses selection rules beside them, so disable/choose are empty here
        vrep = shipped_vaccine_report(
            chart, cfg, config.vaccine_marks_from, hidden, inputs, decisions
        )
    else:
        vrep = select_vaccines(
            ags,
            vaccine_table_for(vaccine_table, chart_subtype(chart)),
            disable=disable,
            choose=choose,
        )
    ids = [f"ag{i}" for i in range(chart.n_antigens)] + [f"sr{j}" for j in range(chart.n_sera)]
    vlabels = {
        ids[m.antigen]: label_text(
            chart.antigens[m.antigen].name,
            # the shipped maps label a reassortant vaccine "egg" (style 08-27); its reassortant
            # name stays in the I7
            "egg" if m.passage_class == "reassortant" else m.passage_class,
            chart.antigens[m.antigen].reassortant,
            abbreviations.table if abbreviations is not None else {},
        )
        for m in vrep.marks
    }
    if abbreviations is not None:  # the place abbreviations the labels used (rule 5)
        inputs["label_abbreviations"] = abbreviations.input()
    if vrep.unused_optional_rules:
        decisions["vaccine_rules_unused_optional"] = list(vrep.unused_optional_rules)
    if disable or choose:
        decisions["vaccines"] = vaccine_rule_records(disable, choose, n_defaults, vrep.used_rules)
    vaccine_flags: list[str] = []
    if colours is not None and vrep.marks:
        # Sarah, Q184: a vaccine is coloured by its named strain's original clade, before
        # passage mutation. Store colours only: a stand-in chart's rows are the round's own.
        # Recoloured after the layout's curation, which reads the colours before vaccines exist.
        try:
            found = colours.for_vaccines(
                chart, [(m.antigen, m.passage_class) for m in vrep.marks], dots, cfg.clade_scheme
            )
        except (MapColouringError, ValueError) as exc:
            raise BuildError(f"{cfg.folder}: vaccine colours: {exc}") from exc
        recoloured = list(dots)
        for v in found:
            recoloured[v.antigen], labels[v.antigen] = v.style, v.labels
            sequenced[v.antigen] = sequenced[v.antigen] or v.style.colour is not None
        dots = recoloured
        decisions["vaccine_colours"] = [v.record() for v in found]
        vaccine_flags = [v.warning for v in found if v.warning]

    # A vaccine recoloured from its named strain keeps its own preparation's sequence: the link
    # says which virus the point is, not where its colour came from.
    points = chart_points(
        chart, xy, labels=labels, sequenced=sequenced, hidden=hidden, sequences=sequences,
        column_bases=column_bases, dot_states=[d.state for d in dots] if dots else None,
        fills=fills_as_is,
    )  # fmt: skip
    passages = unparsed_passages(points)
    if passages["no_passage"] or passages["unreadable"]:
        # counted, never guessed at: such a point cannot be coloured by passage or paired with a
        # serology row, and one of them cost a day in December (Q511)
        decisions["passages"] = passages
    unpainted = unpainted_clades(chart, points, dots, scheme.name)
    if unpainted:
        decisions["unpainted_clades"] = unpainted
    # A stand-in chart's dots are the round's own colours, never looked up in the scheme: no gap
    # could be seen, so nothing is counted, and it says so rather than a 0 that was not measured.
    gaps = scheme_gap_clades(chart, points, dots, scheme.name) if colours is not None else None
    placed = placement_clades(chart, points, dots)
    if placed:
        decisions["painted_by_placement"] = placed

    size = config.frame_size(chart.info.get("V", ""), chart.info.get("A", ""))
    legend = config.legend(chart.info.get("V", ""), chart.info.get("A", ""))
    look = DEFAULT_LOOK
    if legend is not None:
        look = dataclasses.replace(
            DEFAULT_LOOK,
            legend_text_size=legend.text_size,
            legend_row_pitch=legend.row_pitch,
            legend_text_left=legend.text_left,
            legend_padding=legend.padding,
        )
    if legend is not None:  # the round's own legend for this subtype, recorded (rule 5)
        decisions["legend"] = legend.look()
    title_base = map_title(chart, cfg.title, config.titles)
    if fonts is not None:  # the font files the figure is drawn in (rule 5)
        inputs.update(fonts.inputs())
    hand = None
    if cfg.hand_labels is not None:
        # the map's labels placed by hand (af.map.hand): an input, and its rows recorded (rule 9)
        hand = load_hand_labels(cfg.hand_labels)
        inputs["hand_labels"] = {
            "path": str(cfg.hand_labels),
            "sha256": sha256_path(cfg.hand_labels),
        }
        decisions["hand_labels"] = hand.record(cfg.hand_labels)
    note: tuple[str, ...] = ()
    if cfg.note is not None:  # a short note in the frame, on every page (Q323)
        note = cfg.note.text
        decisions["note"] = cfg.note.record()
    outlines: dict[str, PointStyle] | None = None
    outline_record: list[dict[str, Any]] = []
    if config.new_antigen_outlines:
        # the interim reports' outlines for antigens new since the previous reports (Q264 b);
        # each page keeps those it draws in colour, and records its own counts
        outlines, outline_record = new_antigen_outlines(
            chart, points, cfg, config, store, frozenset(vlabels), inputs, store_refs
        )
    # "projection", "stress" and "column_bases" describe the layout drawn, and the comparison
    # reads them from each side: af draws the chart's projection 0, never its lowest-stress
    # projection, because the drawn map is the one a reader has seen (af/chain/seed.py:22-29).
    provenance: dict[str, Any] = {
        "inputs": inputs,
        "projection": 0,
        "stress": drawn_stress,
        "column_bases": {
            "source": column_base_source,
            "minimum_column_basis": projection.minimum_column_basis,
        },
        "drawn_chart": drawn_record,
    }
    if decisions:
        provenance["decisions"] = decisions
    provenance["clades_not_in_scheme"] = (
        gaps if gaps is not None else {"not_measured": "stand-in colouring"}
    )
    if store_refs:
        provenance["store_refs"] = store_refs
    if guard is not None:  # the guarded read this figure came from (af.store.busy)
        provenance["store_read"] = guard.to_json()
    if launch is not None:  # the config that launched the drawing (af's round.toml), and the af
        provenance["launch"] = dict(launch)
    if stand_in:
        provenance["stand_in"] = stand_in
    figures = []
    windows = [
        (
            Window(w.name, w.since),
            title_base + ("" if w.since is None else f" (since {w.since.strftime('%B %Y')})"),
        )
        for w in config.defaults.windows
    ]
    # one frame on all of the map's pages, as shipped (R5 review, 19 Oct 2026): searched, or given
    if cfg.frame is not None:
        frame, record = given_frame(cfg.frame, size)
        provenance.setdefault("decisions", {})["frame"] = record
    else:
        frame = None
    try:
        frame = frame or shared_frame(
            points,
            scheme=scheme,
            windows=windows,
            frame_size=size,
            must_show_since=config.defaults.must_show_since,
            vaccine_labels=vlabels,
            look=look,
            note=note,
            legend_counts=config.legend_count_rule(),
        )
    except FrameError as exc:  # name the map: the frame search knows only its points
        raise BuildError(f"{cfg.folder}: {exc}") from exc
    may_hide = may_hide_ids(chart, cfg)
    if cfg.frame_shift is not None:
        # every page then checks the moved frame still shows the recent antigens (bar may_hide)
        frame, record = shift_frame(frame, cfg.frame_shift)
        provenance.setdefault("decisions", {})["frame_shift"] = record
    hidden_by_frame: set[str] = set()
    editor = None
    if hand is not None:
        # the map's label editor, from its first window's page (af.map.editor)
        chain_input = inputs.get("chain") or {}
        editor = EditorRequest(
            editor_path(out_root, cfg.folder),
            cfg.folder,
            f"{chain_input.get('dataset', cfg.chain)}@{chain_input.get('version', '?')}",
            save_name(cfg.hand_labels, cfg.folder),
        )
    for window, title in windows:
        out = out_root / "map" / cfg.folder / window.name / "v1" / "figure.pdf"
        page_styles, page_provenance = outlines, provenance
        if outlines is not None:
            page_styles, page_record = outlines_on_page(
                points, scheme, window, vlabels, outlines, outline_record,
                config.new_antigen_outline_greys,
            )  # fmt: skip
            page_decisions = {
                **provenance.get("decisions", {}),
                "new_antigen_outlines": page_record,
            }
            page_provenance = {**provenance, "decisions": page_decisions}
        result = finish_map(
            points,
            chart=cfg.folder,
            scheme=scheme,
            window=window,
            title=title,
            frame_size=size,
            frame=frame,
            must_show_since=config.defaults.must_show_since,
            vaccine_labels=vlabels,
            out_pdf=out,
            created=created,
            provenance=page_provenance,
            orientation=ori.report() if ori else None,
            flags=flags,
            look=look,
            styles=page_styles,
            hand=hand,
            editor=editor,
            note=note,
            may_hide=may_hide,
            legend_counts=config.legend_count_rule(),
        )
        editor = None  # one editor per map
        figures.append(result.i7)
        hidden_by_frame.update(result.may_hidden)
    check_may_hide(chart, cfg.folder, may_hide, hidden_by_frame)
    return MapResult(
        cfg.folder,
        tuple(figures),
        tuple(flags),
        time.monotonic() - started,
        dict(decisions.get("lineage_minority", {}).get("other", {})),
        non_ferret_count,
        (
            *(u["warning"] for u in [*unpainted, *placed]),
            *(g["warning"] for g in (gaps or {}).get("clades", []) if g["warning"] is not None),
            *vaccine_flags,
        ),
        _map_page(
            cfg,
            chart,
            projection,
            points,
            scheme,
            frame,
            look,
            windows,
            config,
            provenance,
            vlabels,
        )  # fmt: skip
        if keep_page
        else None,
        gaps,
    )


def may_hide_ids(chart: Chart, cfg: MapConfig) -> frozenset[str]:
    """The map's may_hide designations (its given frame's, or its frame_shift's) as point ids
    (``ag<row>``); empty when neither names any. A designation that matches no antigen is an
    error (design rule 1); one that matches several takes them all, as a hide by designation
    does, and the exact-match check then holds each to it."""
    source = cfg.frame or cfg.frame_shift
    if source is None or not source.may_hide:
        return frozenset()
    rows: dict[str, list[int]] = {}
    for i, a in enumerate(chart.antigens):
        rows.setdefault(designation(a), []).append(i)
    if missing := [d for d in source.may_hide if d not in rows]:
        raise BuildError(
            f"{cfg.folder}: may_hide lists {len(missing)} designation(s) that match "
            f"no antigen, e.g. {missing[0]!r}"
        )
    return frozenset(f"ag{i}" for d in source.may_hide for i in rows[d])


def given_frame(given: RecordedFrameConfig, size: float) -> tuple[Frame, dict[str, Any]]:
    """The map's frame as given (no search), and the record every figure of the map carries."""
    return Frame(given.x, given.y, size), {
        "name": given.name,
        "reason": given.reason,
        "decided": given.decided.isoformat(),
        "given": [given.x, given.y, size],
        "may_hide": list(given.may_hide),
    }


def check_may_hide(chart: Chart, folder: str, may_hide: frozenset[str], hidden: set[str]) -> None:
    """may_hide is exact: every listed antigen must be hidden on some page of the map (each page
    already refused any unlisted one), so a list read from one frame cannot outlive it."""
    if not_hidden := sorted(may_hide - hidden, key=lambda i: int(i[2:])):
        raise BuildError(
            f"{folder}: may_hide lists {len(not_hidden)} antigen(s) the frame hides "
            f"on no page, e.g. {designation(chart.antigens[int(not_hidden[0][2:])])!r}: "
            "may_hide must be exactly what the frame hides"
        )


def shift_frame(frame: Frame, shift: FrameShiftConfig) -> tuple[Frame, dict[str, Any]]:
    """A named hand move of the searched frame (design rule 9), and the record every figure of
    the map carries: the move, its reason, and the frame searched and drawn."""
    moved = dataclasses.replace(frame, x=frame.x + shift.dx, y=frame.y + shift.dy)
    return moved, {
        "name": shift.name,
        "reason": shift.reason,
        "decided": shift.decided.isoformat(),
        "dx": shift.dx,
        "dy": shift.dy,
        "searched": [frame.x, frame.y, frame.size],
        "drawn": [moved.x, moved.y, moved.size],
    }


def new_antigen_outlines(
    chart: Chart,
    points: Sequence[PointIn],
    cfg: MapConfig,
    config: MapsConfig,
    store: Store | None,
    marks: frozenset[str],
    inputs: dict[str, Any],
    store_refs: list[dict[str, str]],
) -> tuple[dict[str, PointStyle], list[dict[str, Any]]]:
    """Each tier's previous report map, read from its pinned chain version and recorded as an
    input of the figure (design rule 5), then the outlines (af.map.new_antigens). A tier that
    reads the stored flag (``stored_new``) reads no previous map: ae wrote the flag when it styled
    the chart, so it is read from the map's styled stand-in chart (``scheme_stand_in``, already
    an input) when it has one, else from the chart drawn."""
    compared = [t for t in config.new_antigen_outlines if t.stored_new is None]
    if compared and store is None:
        raise BuildError(f"{cfg.folder}: new-antigen outlines need --store (the previous maps)")
    loaded: dict[tuple[str, str], Chart] = {}
    previous: list[Chart | None] = []
    for tier in config.new_antigen_outlines:
        if tier.stored_new is not None:
            previous.append(None)
            continue
        assert store is not None  # refused above when any tier compares
        try:
            dataset, version = tier.previous_map(cfg.folder)
        except ValueError as exc:
            raise BuildError(f"{cfg.folder}: {exc}") from exc
        if (dataset, version) not in loaded:
            prev, ref, ace = chain_version_chart(store, dataset, version)
            loaded[dataset, version] = prev
            store_refs.append(ref.to_json())
            inputs[f"previous_map {dataset}@{version}"] = {
                **ref.to_json(),
                "sha256": content_hash(ace),
            }
        previous.append(loaded[dataset, version])
    flags = None
    if cfg.scheme_stand_in and len(compared) < len(config.new_antigen_outlines):
        flags = read_chart(cfg.scheme_stand_in)
    try:
        return new_antigen_styles(
            chart, points, config.new_antigen_outlines, previous, marks, flags
        )
    except ValueError as exc:
        raise BuildError(f"{cfg.folder}: new-antigen outlines: {exc}") from exc


def _map_page(
    cfg: MapConfig,
    chart: Chart,
    projection: Any,
    points: Sequence[PointIn],
    scheme: ColourScheme,
    frame: Any,
    look: Any,
    windows: Sequence[tuple[Window, str]],
    config: MapsConfig,
    provenance: dict[str, Any],
    vaccine_labels: Mapping[str, str],
) -> MapPage:
    if not cfg.chain:
        raise BuildError(f"{cfg.folder}: an addendum needs a map drawn from a chain")
    return MapPage(
        folder=cfg.folder,
        centre=cfg.chain.split("/")[0],
        chain_ref=dict(provenance["inputs"]["chain"]),
        chart=chart,
        projection=projection,
        points=tuple(points),
        scheme=scheme,
        frame=frame,
        look=look,
        windows=tuple(windows),
        must_show_since=config.defaults.must_show_since,
        provenance=provenance,
        vaccine_labels=dict(vaccine_labels),
        clade_scheme=cfg.clade_scheme,
        colour_source=config.colour_source(cfg),
    )


def unpainted_clades(
    chart: Chart, points: Sequence[PointIn], styles: Sequence[DotStyle], scheme: str
) -> list[dict[str, Any]]:
    """One record per supported clade the scheme cannot paint (and one for antigens whose
    sequences support no clade), over the antigens this map draws: Sarah, 8 Oct 2026, a warning,
    never a silent count. The sentence is af.geo.colours.unpainted_warning's, copied verbatim
    downstream (11-reports). Drawn = has coordinates and no hide rule; every window draws the
    same antigens (windows only grey), so one record serves all of them.

    Only the contradicted path's gap (STATE_NO_SCHEME_ROW), as the sentence's words require. A
    gap found on the ordinary path (STATE_NO_SCHEME_ROW_OWN_CLADE) has no supported clade and no
    contradicted loci to speak of: :func:`scheme_gap_clades` counts and warns of those."""
    from af.geo.colours import STATE_NO_SCHEME_ROW, STATE_NO_SUPPORTED, unpainted_warning

    groups: dict[str | None, dict[str, Any]] = {}
    for p, dot in zip(points[: chart.n_antigens], styles, strict=False):
        if dot.state not in (STATE_NO_SCHEME_ROW, STATE_NO_SUPPORTED) or p.xy is None or p.hide:
            continue
        clade = dot.clade if dot.state == STATE_NO_SCHEME_ROW else None
        g = groups.setdefault(clade, {"points": 0, "reference": 0, "tree": Counter()})
        g["points"] += 1
        g["reference"] += bool(p.reference)
        g["tree"][dot.tree_clade] += 1
    out = []
    for clade, g in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0] or "")):
        out.append(
            {
                "clade": clade,
                "tree_clades": dict(sorted(g["tree"].items())),
                "points": g["points"],
                "reference_antigens": g["reference"],
                "scheme": scheme,
                "warning": unpainted_warning(
                    g["points"], clade, g["tree"], scheme, reference=g["reference"]
                ),
            }
        )
    return out


def scheme_gap_clades(
    chart: Chart, points: Sequence[PointIn], styles: Sequence[DotStyle], scheme: str
) -> dict[str, Any]:
    """af.geo.colours.scheme_gap_report over the antigens this map draws whose own clade the
    scheme has no row for (the ordinary path, STATE_NO_SCHEME_ROW_OWN_CLADE). Always made, zero
    included (Q408; 00, 2 Dec 2026). Drawn as for :func:`unpainted_clades`, and the share is of
    the antigens this map draws, whatever their state."""
    from af.geo.colours import STATE_NO_SCHEME_ROW_OWN_CLADE, scheme_gap_report

    drawn = 0
    counts: dict[str, tuple[int, int | None]] = {}
    for p, dot in zip(points[: chart.n_antigens], styles, strict=False):
        if p.xy is None or p.hide:
            continue
        drawn += 1
        if dot.state == STATE_NO_SCHEME_ROW_OWN_CLADE:
            n, reference = counts.get(dot.clade, (0, 0))
            counts[dot.clade] = (n + 1, (reference or 0) + bool(p.reference))
    return scheme_gap_report(counts, drawn, scheme)


def placement_clades(
    chart: Chart, points: Sequence[PointIn], styles: Sequence[DotStyle]
) -> list[dict[str, Any]]:
    """The antigens this map draws painted by tree placement alone (Sarah, Q183 b, 14 Oct 2026:
    a contradicted clade with no supported ancestor is coloured by placement, flagged): one
    record with af.geo.colours.placement_warning's sentence, copied verbatim downstream
    (11-reports), or none. Drawn as for :func:`unpainted_clades`."""
    from af.geo.colours import BASIS_PLACEMENT, placement_warning

    n, reference, tree = 0, 0, Counter[str]()
    for p, dot in zip(points[: chart.n_antigens], styles, strict=False):
        if dot.basis != BASIS_PLACEMENT or p.xy is None or p.hide:
            continue
        n += 1
        reference += bool(p.reference)
        tree[dot.tree_clade] += 1
    if not n:
        return []
    return [
        {
            "tree_clades": dict(sorted(tree.items())),
            "points": n,
            "reference_antigens": reference,
            "warning": placement_warning(n, tree, reference=reference),
        }
    ]


# ---------------------------------------------------------------- the command


def _iso(day: dt.date | None) -> str | None:
    return day.isoformat() if day is not None else None


def vaccine_rule_records(
    disable: Sequence[VaccineDisable],
    choose: Sequence[VaccineChoice],
    n_defaults: int,
    used: set[VaccineDisable | VaccineChoice],
) -> list[dict[str, Any]]:
    """Every vaccine rule this map was built with, in order (the subtype defaults, then the
    map's own), each with whether it matched anything on this chart. A rule with no recorded
    date has ``decided`` null, so a report can say the date is missing rather than omit it."""
    out: list[dict[str, Any]] = []
    for n, d in enumerate(disable):
        out.append(
            {
                "rule": "disable",
                "scope": "subtype default" if n < n_defaults else "map",
                "name": d.name,
                "passage": d.passage,
                "reason": d.reason,
                "decided": d.decided,
                "optional": d.optional,
                "used": d in used,
            }
        )
    for c in choose:
        out.append(
            {
                "rule": "choose",
                "scope": "map",
                "name": c.name,
                "passage": c.passage,
                "passage_class": c.passage_class,
                "reason": c.reason,
                "decided": c.decided,
                "optional": c.optional,
                "used": c in used,
            }
        )
    return out


def shipped_vaccine_report(
    chart: Chart,
    cfg: MapConfig,
    marks_from: VaccineMarksFrom,
    hidden: dict[int, str],
    inputs: dict[str, Any],
    decisions: dict[str, Any],
) -> VaccineReport:
    """The shipped map's vaccine marks (af.map.shipped_vaccines). The vaccines it did not draw
    join ``hidden``; the styled chart is an input with its hash, and the counts per outcome
    (marked, hidden_size_0, dot_unmarked) are recorded and printed.

    A marked vaccine is drawn even when one of the round's hides hides it: the shipped vaccine
    style shows its points explicitly, after the style hides, so the shipped page draws it. Each
    such override is recorded with the hide it overrode (design rule 9)."""
    path = marks_from.chart(cfg.folder)
    if not path.is_file():
        raise BuildError(f"{cfg.folder}: vaccine_marks_from: no styled chart {path}")
    try:
        style, shipped = load_shipped_vaccines(path, cfg.clade_scheme)
        marks = shipped_marks(chart.antigens, shipped, style, path)
    except ShippedVaccineError as exc:
        raise BuildError(f"{cfg.folder}: vaccine_marks_from: {exc}") from exc
    overrides = [
        {"antigen": m.antigen, "designation": designation(chart.antigens[m.antigen]), "hide": why}
        for m in marks.report.marks
        if (why := hidden.pop(m.antigen, None)) is not None
    ]
    for i, why in marks.hidden.items():
        hidden.setdefault(i, why)
    inputs["vaccine_marks"] = {"path": str(path), "sha256": sha256_path(path)}
    decisions["vaccine_marks_from"] = {**marks_from.record(), **marks.record}
    if overrides:
        decisions["vaccine_marks_from"]["shown_over_hides"] = overrides
    counts = marks.record["counts"]
    print(
        f"{cfg.folder}: shipped vaccines {sum(counts.values())}: "
        + ", ".join(f"{k} {n}" for k, n in counts.items())
        + (f"; {len(overrides)} marked shown over a round hide" if overrides else ""),
        file=sys.stderr,
    )
    return marks.report


def load_vaccine_defaults(path: Path | None) -> dict[str, tuple[VaccineDisable, ...]]:
    """Subtype-wide vaccine rules shared by every round (one editable copy, design rule 6)."""
    if path is None:
        return {}
    import tomllib

    with path.open("rb") as f:
        data = tomllib.load(f)
    out: dict[str, tuple[VaccineDisable, ...]] = {}
    for subtype, rows in (data.get("disable") or {}).items():
        out[subtype] = tuple(
            VaccineDisable(
                r["name"],
                r.get("passage", "any"),
                r["reason"],
                bool(r.get("optional", True)),
                dt.date.fromisoformat(str(r["decided"])).isoformat() if "decided" in r else None,
            )
            for r in rows
        )
    return out


def build(
    config: MapsConfig,
    *,
    store_root: Path | None,
    out_root: Path,
    vaccine_list: Mapping[str, Sequence[Any]] | Sequence[Any],
    vaccine_defaults: dict[str, tuple[VaccineDisable, ...]],
    only: Sequence[str] = (),
    created: dt.datetime | None = None,
    log: Any = print,
    ignore_busy: bool = False,
    addenda: Path | None = None,
    launch: Mapping[str, Any] | None = None,
) -> list[MapResult]:
    """Build every configured map (or just ``only``). Raises on the first failure.

    ``addenda`` (a round's addenda.toml): after the maps, draw the addenda from them
    (:mod:`af.map.addenda`). Without it nothing about the maps changes.

    ``ignore_busy`` builds while a batch is writing the store, for diagnosis only (the command
    line's explicit ``--ignore-busy``); every figure's provenance then says it did.

    ``launch`` (:func:`launch_of`) goes into every figure's provenance as ``launch``."""
    created = created or dt.datetime.now(dt.UTC)
    store = Store(store_root) if store_root is not None else None
    wanted = [m for m in config.maps if not only or m.folder in only]
    missing = sorted(set(only) - {m.folder for m in config.maps})
    if missing:
        raise BuildError(f"no such map(s) in the config: {', '.join(missing)}")
    addenda_config = load_addenda(addenda) if addenda is not None else None  # fail early
    with ExitStack() as stack:
        # One guarded read of the store for the whole run: no build while a batch is writing
        # it, and none whose inputs moved while it ran (af.store.busy). Each figure records it.
        guard = (
            stack.enter_context(store.reading("map-build", override=ignore_busy))
            if store is not None
            else None
        )
        colours = None
        # An addendum reads its sera's strains from the store join, whatever colours its maps
        # take: a stand-in map keeps its stand-in colours (only the maps below get colours).
        if addenda_config is not None or any(config.colour_source(m) == "store" for m in wanted):
            if store is None:
                raise BuildError("store colouring configured but no --store given")
            started = time.monotonic()
            from af.seq.matching_rules import matching_rules
            from af.serology.update import require_current
            from af.store import StoreError

            # A serology store built before a lab's latest tables leaves that lab's newest antigens
            # uncoloured, and nothing on the figure would say why. Refuse instead (10-serology's
            # guard, the same one geo and stat use).
            try:
                require_current(store)
            except StoreError as exc:
                raise BuildError(str(exc)) from exc
            if config.af_data is None:
                raise BuildError("store colouring needs af_data (the acmacs-f-data checkout)")
            names = None
            if (path := config.colouring.chart_names) is not None:
                from af.map.chart_join import ChartJoinError, chart_name_rules

                assert config.colouring.chart_names_sha256 is not None  # checked by the config
                try:
                    names = chart_name_rules(
                        config.af_data, path, config.colouring.chart_names_sha256
                    )
                except ChartJoinError as exc:
                    raise BuildError(str(exc)) from exc
            colours = StoreColours(
                store,
                config.colouring,
                matching_rules(config.af_data, config.colouring.sequence_pin),
                versions=dict(config.colouring.versions) or None,
                ignore_busy=ignore_busy,
                chart_names=names,
            )
            log(f"{'colouring':24s} {time.monotonic() - started:5.1f}s  store join and user tables")
        # Read once per run. Every map built from a round config reports its non-ferret sera; a
        # config made in code without af_data reports none.
        markers = (
            read_markers(config.af_data / SERA_MARKERS) if config.af_data is not None else None
        )
        # The whole drawing, label placement included, runs in the round's fonts (af.util.fonts).
        fonts = load_fonts(config.figures) if config.figures is not None else None
        if fonts is not None:
            stack.enter_context(fonts.context())
        abbreviations = (
            LabelAbbreviations.read(config.label_abbreviations)
            if config.label_abbreviations is not None
            else None
        )
        # A map's own clade_tables (opt-in, a past round styled from two commits): the same join,
        # the user's tables read again from that snapshot, once per snapshot.
        own_tables: dict[Any, StoreColours] = {}

        def colours_for(cfg: MapConfig) -> StoreColours | None:
            if colours is None or config.colour_source(cfg) != "store":
                return None
            if cfg.clade_tables is None:
                return colours
            if cfg.clade_tables not in own_tables:
                try:
                    tables = cfg.clade_tables.resolve()
                except ValueError as exc:
                    raise BuildError(f"{cfg.folder}: clade_tables: {exc}") from exc
                own_tables[cfg.clade_tables] = colours.with_clade_tables(tables)
            return own_tables[cfg.clade_tables]

        results = []
        for cfg in wanted:
            result = build_map(
                cfg,
                config,
                store=store,
                out_root=out_root,
                vaccine_table=vaccine_list,
                vaccine_defaults=vaccine_defaults,
                created=created,
                colours=colours_for(cfg),
                sera_markers=markers,
                guard=guard,
                fonts=fonts,
                abbreviations=abbreviations,
                keep_page=addenda_config is not None,
                launch=launch,
            )
            results.append(result)
            flags = f" flags={len(result.flags)}" if result.flags else ""
            other = sum(result.lineage_minority.values())
            lineage = f" other-lineage antigens={other} {result.lineage_minority}" if other else ""
            if result.non_ferret_sera:
                lineage += f" NON-FERRET SERA={result.non_ferret_sera}"
            n = len(result.figures)
            log(f"{cfg.folder:24s} {result.seconds:5.1f}s  {n} figures{flags}{lineage}")
            for f in result.flags:
                log(f"    flag: {f}")
            for w in result.warnings:
                log(f"    {w}")
            g = result.scheme_gaps
            log(
                "    clades not in the scheme: not measured (stand-in colouring)"
                if g is None
                else f"    clades not in the scheme: {g['warned_clades']} warned about; "
                f"{g['gap']} of {g['drawn']} {g['unit']}"
            )
        if colours is not None and (join := colours.chart_join) is not None:
            # A table row no point of this run used: reported, not an error, since a run may
            # build some of a round's maps (design rule 1: counted).
            unused = join.unused()
            log(
                f"{'chart names':24s} {len(join.names.rows) - len(unused)} of "
                f"{len(join.names.rows)} rows used"
                + (f"; unused lines {', '.join(map(str, unused[:20]))}" if unused else "")
                + (" ..." if len(unused) > 20 else "")
            )
        if addenda_config is not None:
            _build_addenda(addenda_config, results, colours, config, out_root, created, log)
        return results


def _build_addenda(
    addenda_config: AddendaConfig,
    results: Sequence[MapResult],
    colours: StoreColours | None,
    config: MapsConfig,
    out_root: Path,
    created: dt.datetime,
    log: Any,
) -> None:
    from af.seq.matching_rules import LABS
    from af.tables.labs import read_labs

    assert colours is not None  # built whenever addenda are
    if config.af_data is None:
        raise BuildError("addenda need af_data (the labs table)")
    pages = {r.folder: r.page for r in results if r.page is not None}
    ctx = AddendaContext(
        colours=colours,
        since=addenda_config.since,
        out_root=out_root,
        created=created,
        labs={lab.code: lab for lab in read_labs(config.af_data / LABS)},
    )
    started = time.monotonic()
    for a in run_addenda(addenda_config, pages, ctx):
        log(
            f"{a.directory.name:24s} {time.monotonic() - started:5.1f}s  "
            f"{len(a.figures)} figures, sera {a.selection['sections']}"
        )


def launch_of(config: Path) -> dict[str, Any]:
    """What launched a drawing: the config (path and sha256; Q626, the af command's round.toml)
    and the af that drew (``running_af``: commit and release). A figure then says which round
    settings and which release made it, without a build log."""
    from af.util.launch import file_record
    from af.util.running import running_af

    return {"config": file_record(config, text=False), "af": running_af()}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI. Every input is explicit; nothing is read from the environment (design rule 4)."""
    parser = argparse.ArgumentParser(
        prog="python -m af.map.build", description="Build a round's antigenic map figures."
    )
    parser.add_argument("--config", type=Path, required=True, help="round config/maps.toml")
    parser.add_argument("--out", type=Path, required=True, help="figure root to write under")
    parser.add_argument("--store", type=Path, help="store root (needed for maps built from chains)")
    parser.add_argument("--only", action="append", default=[], metavar="FOLDER")
    parser.add_argument(
        "--ignore-busy",
        action="store_true",
        help="build while a batch is writing the store (diagnosis only; recorded in provenance)",
    )
    parser.add_argument(
        "--addenda", type=Path, help="round config/addenda.toml: also draw the addenda's figures"
    )
    parser.add_argument(
        "--launch-config",
        type=Path,
        help="the config that launched this drawing (the af command's round.toml): its path and"
        " sha256, with the drawing af, go into every figure's provenance",
    )
    args = parser.parse_args(argv)
    try:
        from af.map.roundconfig import load_maps_config, load_vaccine_list

        config, vaccine_list_path = load_maps_config(args.config)
        results = build(
            config,
            store_root=args.store,
            out_root=args.out,
            vaccine_list=load_vaccine_list(vaccine_list_path),
            vaccine_defaults=load_vaccine_defaults(config.vaccine_defaults),
            only=args.only,
            ignore_busy=args.ignore_busy,
            addenda=args.addenda,
            launch=launch_of(args.launch_config) if args.launch_config else None,
        )
    except (BuildError, StoreError, ValueError, OSError) as exc:  # FontError is a ValueError
        print(f"af.map.build: {exc}", file=sys.stderr)
        return 1
    print(f"{len(results)} map(s), {sum(len(r.figures) for r in results)} figures -> {args.out}")
    return 0


def vaccine_table_for(
    tables: Mapping[str, Sequence[Any]] | Sequence[Any], row: Subtype
) -> Sequence[Any]:
    """The curated rows for one subtype, under the key acmacs-data uses for it (the subtype
    table's ``acmacs_data``: "BV" for B/Victoria). The list also carries "-disabled",
    "-seasonal" and historical tables that are NOT a current map's vaccines; only the
    subtype's own table is read. A subtype with no table is an error, not an empty map."""
    if not isinstance(tables, Mapping):
        return list(tables)  # already a flat list (a caller that selected for us)
    if row.acmacs_data not in tables:
        raise BuildError(
            f"the curated vaccine list has no table {row.acmacs_data!r} for {row.name} "
            f"(it has {', '.join(sorted(tables))})"
        )
    return tables[row.acmacs_data]


def _passage(word: str) -> Any:
    """A config passage word, checked against the classes af knows (never a silent 'any')."""
    if word not in ("any", "cell", "egg", "reassortant"):
        raise BuildError(f"unknown passage {word!r}: expected any, cell, egg or reassortant")
    return word


def _class(word: str) -> Any:
    if word not in ("cell", "egg", "reassortant"):
        raise BuildError(f"unknown passage class {word!r}: expected cell, egg or reassortant")
    return word


def _table_only_bases(
    chart: Chart, projection: Any, layout: FloatArray, rule: Any
) -> tuple[Any, FloatArray, dict[str, Any]]:
    """The older pipeline's post-download strip, as a named decision: the table's own column bases
    (af.chart.column_bases.table_only_bases), then ONE relax of every point from ``layout`` (the
    chain's), no random start and no grid. Returns the new projection, the relaxed layout and the
    record: the bases changed, and the stress under the old bases, under the new ones before the
    relax, and after it, with how far the points moved."""
    _, stress_old = relaxer_for(chart, projection=projection)
    before = float(stress_old(layout))
    result = table_only_bases(chart, projection)
    relax, stress_new = relaxer_for(chart, projection=result.projection)
    at_start = float(stress_new(layout))
    relaxed, after = relax(layout, np.ones(layout.shape[0], dtype=np.bool_))
    moved = np.linalg.norm(relaxed - layout, axis=1)
    moved = moved[np.isfinite(moved)]
    changed = [c for c in result.changes if c.before != c.after]
    record = {
        "name": rule.name,
        "reason": rule.reason,
        "decided": rule.decided.isoformat(),
        "sera": len(result.changes),
        "changed": len(changed),
        "changes": [
            {"designation": c.designation, "before": c.before, "after": c.after} for c in changed
        ],
        "relax": "one relax of every point from the chain's layout (no random start, no grid)",
        "stress": {"old_bases": before, "new_bases_before_relax": at_start, "after_relax": after},
        "moved": {
            "points": int(moved.size),
            "mean": float(moved.mean()) if moved.size else 0.0,
            "max": float(moved.max()) if moved.size else 0.0,
        },
    }
    return result.projection, relaxed, record


def relaxer_for(chart: Chart, projection_no: int = 0, projection: Any = None) -> tuple[Any, Any]:
    """`(relax, stress)` bound to this chart's optimiser problem.

    `relax(start, movable)` minimises from `start` holding everything outside `movable`, which is
    what a curation move needs: the moved points settle and the rest of the map follows. Built
    from the projection's own arrays, so a projection carrying its own forced column bases (a
    chain stage that lowered some) is measured against those, not the chart's.

    A row of the layout with no coordinates is a point off the map, and both functions leave it
    out exactly as a disconnected one (:data:`af.map.curate.Relax`: such rows "stay NaN"). The
    optimiser core would otherwise give it a random place, which a chain's new points need and a
    finishing move must never do, and its stress would be NaN, which no cap can judge. Charts
    normally disconnect such points themselves, by their list or by having too few titres;
    :func:`without_coordinates` names those that are left out only here, for the record.

    A stress that is still not a number after that is refused, never compared.
    """
    from af.map.optimise import MapProblem, relax, stress

    if projection is None:
        projection = chart.projections[projection_no]
    arrays = chart.optimiser_arrays(projection.minimum_column_basis, projection)
    disconnected = np.asarray(arrays["disconnected"], dtype=np.bool_)
    base = {k: v for k, v in arrays.items() if k not in ("start_layout", "disconnected")}

    def off_map(layout: FloatArray) -> Any:
        return disconnected | ~np.isfinite(layout).all(axis=1)

    def finite(value: float, what: str) -> float:
        if not np.isfinite(value):
            raise BuildError(f"{what} stress is {value}: a stress that is not a number is refused")
        return value

    def do_relax(start: FloatArray, movable: Any) -> tuple[FloatArray, float]:
        start = np.asarray(start, dtype=float)
        off = off_map(start)
        # A point off the map takes no part in the stress, so it must not ALSO be called
        # unmovable: the optimiser rejects that combination, and "held still" means nothing for a
        # point with no coordinates.
        held_still = ~np.asarray(movable, dtype=np.bool_) & ~off
        held = MapProblem(
            **{k: v for k, v in base.items() if k != "unmovable"},
            disconnected=off,
            unmovable=held_still,
        )
        result = relax(held, n_starts=1, seed=0, start_layout=start)
        best = result.projections[0]
        return np.asarray(best.layout, dtype=float), finite(float(best.stress), "the relaxed")

    def do_stress(layout: FloatArray) -> float:
        layout = np.asarray(layout, dtype=float)
        problem = MapProblem(**base, disconnected=off_map(layout))
        return finite(float(stress(problem, layout)), "the layout's")

    return do_relax, do_stress


def without_coordinates(chart: Chart, projection: Any, layout: FloatArray) -> list[int]:
    """Points with no coordinates that the chart does not disconnect (by its list or by too few
    titres): the ones :func:`relaxer_for` alone keeps off the map. A malformed chart, counted."""
    arrays = chart.optimiser_arrays(projection.minimum_column_basis, projection)
    disconnected = np.asarray(arrays["disconnected"], dtype=np.bool_)
    no_xy = ~np.isfinite(np.asarray(layout, dtype=float)).all(axis=1)
    return [int(i) for i in np.flatnonzero(no_xy & ~disconnected)]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
