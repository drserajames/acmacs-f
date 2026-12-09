"""Each arm's map, and the numbers that say what the variant did to it.

Both arms are seeded from the SAME production map and relaxed with the same seed, so the pair
answers "what does this change do to this map?" rather than "what does a fresh search find?".
That is the question a variant usually raises, and it is the cheap one: a seeded relax on the
biggest map costs single-digit CPU-seconds, against ~105 for one scratch start (06, 9 Dec 2026).

**The base arm is the control, and its numbers are printed beside the variant's.** The base
config seeded from the production map does not land exactly on that map: the merge may differ
from the published one, and the minimiser moves points. Whatever the base arm moves is therefore
the floor below which a variant's movement means nothing, and a variant number quoted without
it is unreadable. This is the same discipline as a chain arm not being a noise floor by
assumption: measure the control, then compare.

Distances are measured after a rigid fit (`af.chart.procrustes`: rotation, reflection and
translation, no scaling), because stress is invariant under all three and raw coordinate
differences between two maps are meaningless.

Why this does not call `af.chain.reference.seeded_relax`, which is otherwise the same
computation: that function starts with `seed_projection(chart, DRAWN)`, because it exists to
measure a FINISHED map against a reference, and it needs the map's own layout for its stress and
for the map-fitted placement. An explore arm's chart has just been merged and has no projection
at all, so it has no own layout to read. The placement itself is still af's — `seeded_start`
puts the seed map's coordinates on every point that pairs and leaves the rest NaN — and the
relax is `af.map.optimise.relax(start_layout=...)`, the chain's incremental arm, as the
measurement on 9 Dec used. The seed map's stress is therefore reported on each arm's own
problem rather than taken from the seed map's record, which is the honest comparison when the
arms' tables differ.
"""

from __future__ import annotations

import logging
import resource
from dataclasses import dataclass
from typing import Any

import numpy as np

from af.chain.reference import composition, seeded_start
from af.chart.ace import read_chart
from af.chart.model import Chart
from af.chart.procrustes import procrustes
from af.explore.merge import Arm, ExploreError

# The movement thresholds and the length of the movers list are the report comparison's, not new
# ones: a distance on an explore page means what it means on a procrustes page (af/report/compare).
from af.report.compare.arrows import FAR, LARGEST, THRESHOLD

NUMERICS = "strict-fp-1"  # the arithmetic published chains are made under


@dataclass(frozen=True)
class Mapped:
    """One arm's map: the layout it reached, its stress, and how far it sits from the seed map."""

    label: str
    layout: np.ndarray
    stress: float
    # The seed map's arrangement scored on THIS arm's problem, as the starting point the relax
    # improved on. It is only comparable with `stress` when every point was seeded: a point the
    # seed map does not hold has no coordinates, counts as at the origin here, and inflates the
    # figure. `seed_stress_is_comparable` says which case this is, so the page never prints the
    # pair as a before/after when it is not one.
    seed_stress: float
    placement: str
    cpu_seconds: float
    seeded_points: int
    points: int
    rmsd_to_seed: float  # after a rigid fit, over the points the seed map placed

    @property
    def seed_stress_is_comparable(self) -> bool:
        return self.seeded_points == self.points

    def to_json(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "stress": self.stress,
            "seed_stress": self.seed_stress,
            "seed_stress_is_comparable": self.seed_stress_is_comparable,
            "unseeded_points": self.points - self.seeded_points,
            "placement": self.placement,
            "cpu_seconds": round(self.cpu_seconds, 1),
            "seeded_points": self.seeded_points,
            "points": self.points,
            "rmsd_to_seed": self.rmsd_to_seed,
        }


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def map_arm(
    arm: Arm,
    seed_map: Chart,
    *,
    starts: int,
    seed: int,
    threads: int,
    projection: int = 0,
    scratch: bool = False,
) -> Mapped:
    """Relax one arm's merged chart from `seed_map`'s coordinates.

    `projection` defaults to 0 because projection 0 is the map that was DRAWN, which is the map
    a question about "this map" means; on a hand-adjusted chart it is not the lowest-stress one
    (Q381a), so taking the best would seed from a map no report ever showed.

    With `scratch`, every point starts at random instead: the chain's SCRATCH arm, answering
    "what does a fresh search find?" rather than "what does this change do to this map?". The
    seed map is still read, and the distance from it still reported, because "how far did the
    fresh search land from the published map?" is the first thing to ask of a scratch result.

    A scratch arm follows the arm's OWN `scratch_precision` and `scratch_refine`, which is to
    say production's: by default every start is relaxed rough and the best `scratch_refine` are
    then refined fine (`af.chain.backend`). Running every start fine instead would be a search
    no chain performs, so its answer would not be the answer promoting the variant would give
    — and that is the one thing an explore run must not get wrong.
    """
    from af.map.optimise import MapProblem, refine, relax, stress

    chart = arm.merged.chart
    pairs = composition(chart, seed_map)
    ag, sr = pairs.pop("_pairs")
    if not ag and not sr:
        raise ExploreError(
            f"{arm.label}: the merged chart shares no point with the seed map, so there is"
            " nothing to seed from; check that the seed map is this dataset's"
        )
    arrays = arm.merged.arrays
    start = seeded_start(chart, seed_map, projection, (ag, sr))
    # A point the seed map does not place comes back NaN, and `relax` places exactly those at
    # random and minimises the whole map: that IS the chain's incremental arm, so the NaN rows
    # are left as they are rather than zeroed. `not_seeded` is only for the fit below, which
    # measures how far the map moved from the arrangement it was seeded with: a point that was
    # never seeded has no such distance, and a disconnected one has no position to speak of.
    not_seeded = np.asarray(arrays["disconnected"], bool) | ~np.isfinite(start).all(axis=1)
    problem = MapProblem(
        titre_value=arrays["titre_value"],
        titre_type=arrays["titre_type"],
        column_bases=np.asarray(arrays["column_bases"], dtype=float),
        disconnected=np.asarray(arrays["disconnected"], bool),
        dodgy_is_regular=bool(arrays.get("dodgy_is_regular", False)),
        avidity_adjust=arrays.get("avidity_adjust"),
        unmovable=arrays.get("unmovable"),
        numerics=NUMERICS,
    )
    seeded_points = 0 if scratch else int(np.isfinite(start).all(axis=1).sum())
    options = arm.cfg.options
    rough = scratch and options.scratch_precision == "rough"
    started = _cpu()
    result = relax(
        problem,
        n_starts=starts,
        seed=seed,
        start_layout=None if scratch else start,
        precision="rough" if rough else "fine",
        threads=threads,
    )
    projections = result.projections
    if rough:  # the best few refined fine, as a chain's scratch map is (af.chain.backend)
        projections = refine(problem, projections, n_best=options.scratch_refine, threads=threads)
    cpu = _cpu() - started
    layout = np.asarray(projections[0].layout, dtype=float)
    # the seed map's own arrangement, scored on THIS arm's problem: the stress to compare with
    placed = np.nan_to_num(start, nan=0.0)
    seed_stress = float(stress(problem, placed))
    keep = np.isfinite(start).all(axis=1) & ~not_seeded
    fit = procrustes(start[keep], layout[keep])
    mapped = Mapped(
        label=arm.label,
        layout=layout,
        stress=float(projections[0].stress),
        seed_stress=seed_stress,
        placement=("scratch rough+refine" if rough else "scratch" if scratch else "seeded"),
        cpu_seconds=cpu,
        seeded_points=seeded_points,
        points=chart.n_points,
        rmsd_to_seed=fit.rmsd,
    )
    logging.info(
        "%s: stress %.4f (seed map %.4f), %d/%d points seeded, RMSD to the seed map %.3f,"
        " %.1f CPU-s",
        mapped.label,
        mapped.stress,
        mapped.seed_stress,
        mapped.seeded_points,
        mapped.points,
        mapped.rmsd_to_seed,
        cpu,
    )
    return mapped


def read_seed_map(path: Any) -> Chart:
    """The production map both arms seed from. It must carry a projection to seed with."""
    chart = read_chart(path)
    if not chart.projections:
        raise ExploreError(f"{path}: no projection to seed from")
    return chart


@dataclass(frozen=True)
class Paired:
    """The two arms' layouts over the points they share: row i is the same virus or serum."""

    variant: np.ndarray
    base: np.ndarray
    names: list[str]
    is_serum: np.ndarray  # antigens and sera are drawn differently, as every acmacs map draws them


def paired_layouts(base: Arm, variant: Arm, base_map: Mapped, variant_map: Mapped) -> Paired:
    """The two arms' layouts, row for row over the points they share, with those points' names.

    The arms can differ in composition — that is often the point of the variant — so they are
    paired by identity (`af.chain.reference.composition`'s staged pairing, the same one a
    reference check uses), never by index (design rule 2).
    """
    pairs = composition(variant.merged.chart, base.merged.chart)
    ag, sr = pairs.pop("_pairs")
    v_chart, b_chart = variant.merged.chart, base.merged.chart
    rows_v, rows_b, names, serum = [], [], [], []
    for v_index, b_index in sorted(ag.items()):
        rows_v.append(variant_map.layout[v_index])
        rows_b.append(base_map.layout[b_index])
        names.append(v_chart.antigens[v_index].name)
        serum.append(False)
    for v_index, b_index in sorted(sr.items()):
        rows_v.append(variant_map.layout[v_chart.n_antigens + v_index])
        rows_b.append(base_map.layout[b_chart.n_antigens + b_index])
        names.append(f"SERUM {v_chart.sera[v_index].name}")
        serum.append(True)
    if len(names) < 3:
        raise ExploreError(
            f"the two arms share only {len(names)} points: too few to fit, so no map comparison"
            " is possible (the variant changed the composition almost entirely)"
        )
    return Paired(
        np.asarray(rows_v, float),
        np.asarray(rows_b, float),
        names,
        np.asarray(serum, bool),
    )


def compare_maps(
    base: Arm,
    variant: Arm,
    base_map: Mapped,
    variant_map: Mapped,
    *,
    top: int = LARGEST,
) -> dict[str, Any]:
    """The variant against the base: stress, procrustes RMS, and the top movers by name.

    Every movement number comes with the base arm's own movement from the seed map, so a reader
    can see at once whether the variant moved anything more than the control did.
    """
    paired = paired_layouts(base, variant, base_map, variant_map)
    v_rows, b_rows, names = paired.variant, paired.base, paired.names
    fit = procrustes(b_rows, v_rows)
    distances = fit.distances
    order = np.argsort(np.nan_to_num(distances, nan=-1.0))[::-1][:top]
    movers = [
        {"name": names[i], "distance": round(float(distances[i]), 3)}
        for i in order
        if np.isfinite(distances[i])
    ]
    finite = distances[np.isfinite(distances)]
    return {
        "stress": {"base": base_map.stress, "variant": variant_map.stress},
        "stress_change": variant_map.stress - base_map.stress,
        "procrustes_rmsd": fit.rmsd,
        # RMedSD beside the RMSD, as the report comparison prints it (Sarah, 6 Dec 2026): a
        # handful of large moves lift the RMSD and leave the median where it was, and the pair
        # says which of the two a variant did.
        "procrustes_rmedsd": float(np.sqrt(np.median(finite**2))) if finite.size else float("nan"),
        "largest_move": float(finite.max()) if finite.size else float("nan"),
        "common_points": fit.n_common,
        "control_rmsd_to_seed_map": base_map.rmsd_to_seed,
        "variant_rmsd_to_seed_map": variant_map.rmsd_to_seed,
        "above_control": fit.rmsd > base_map.rmsd_to_seed,
        "threshold": THRESHOLD,
        "far": FAR,
        f"moved_gt_{THRESHOLD:g}": int((np.nan_to_num(distances) > THRESHOLD).sum()),
        f"moved_gt_{FAR:g}": int((np.nan_to_num(distances) > FAR).sum()),
        "top_movers": movers,
        # Paired points the fit could not measure: their coordinates are NaN, which on a
        # merged chart means disconnected. Not a pairing failure — rows only one arm holds
        # are counted by `af.explore.merge.compare_tables`.
        "points_without_distance": int((~np.isfinite(distances)).sum()),
    }


def column_base_changes(base: Arm, variant: Arm) -> dict[str, Any]:
    """Per-serum column-base differences between the arms, by serum name, with counts.

    Column bases decide every distance on the map, so a variant that moves them has changed the
    problem rather than the search: this is the first thing to read on the page (and the reason
    `compare_column_bases` comes before comparing maps at all).
    """
    v_chart, b_chart = variant.merged.chart, base.merged.chart
    pairs = composition(v_chart, b_chart)
    _, sr = pairs.pop("_pairs")
    v_bases = np.asarray(variant.merged.arrays["column_bases"], float)
    b_bases = np.asarray(base.merged.arrays["column_bases"], float)
    changed = []
    for v_index, b_index in sorted(sr.items()):
        v, b = float(v_bases[v_index]), float(b_bases[b_index])
        if v != b:
            changed.append(
                {"serum": v_chart.sera[v_index].name, "base": b, "variant": v, "change": v - b}
            )
    return {
        "sera_paired": len(sr),
        "sera_changed": len(changed),
        "sera_only_base": b_chart.n_sera - len(sr),
        "sera_only_variant": v_chart.n_sera - len(sr),
        "changes": changed,
    }
