"""Per-step diagnostics: measured when a step runs, judged when the review page is built.

`step_diagnostics` records numbers only (in `step.json`), with generous recording floors.
`flags` turns them into warnings using `Thresholds`. Keeping the judgement out of the step
means a threshold can be tuned without remaking any map, and there is one copy of each
fact: the measurement.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

import numpy as np

import af.chart.control as control
from af.chart.model import Chart
from af.chart.procrustes import procrustes
from af.chart.titre import Titre, TitreType

# what a step records (lower than any sensible flag threshold)
RECORD_MOVED = 0.5  # map units between consecutive steps
RECORD_SLACK = 0.5  # column-basis slack
# A point placed differently in maps of the same basin with near-equal stress (1 Oct 2026: at one
# H1 step, one antigen with 7 titres sat 0.50 apart in two HPC builds of the same map, every other
# point under 0.03; titre counts do not flag it). Recorded per step from the chosen kind's maps.
RECORD_TWO_POSITION = 0.1  # map units
NEAR_BEST = 0.001  # maps within this relative stress of the best are near-equal
SAME_BASIN_RMSD = 0.1  # ...and in the same basin when their Procrustes RMSD to it is below this
NEAR_BEST_LIMIT = 200  # maps compared at most (they are sorted by stress)


@dataclass(frozen=True)
class Thresholds:
    moved_far: float = 1.0  # map units a common point may move between steps
    moved_far_count: int = 3  # a step is flagged when at least this many points moved far
    stress_jump: float = 0.15  # relative rise in stress per titre vs the previous step
    scratch_beats_incremental: float = 0.01  # scratch lower by this: incremental is stuck
    # Incremental and scratch this close (relative), yet different maps: another compiler or BLAS
    # can pick the other one, and every later step follows it. Measured on 28 Sep 2026: the same
    # h3 step's scratch stress differed by 1.30 (~0.09%) between a laptop and an HPC build.
    near_tie: float = 0.001
    near_tie_rmsd: float = 0.1  # below this the two maps are the same basin: the choice is moot
    basin_rmsd: float = 0.5  # reported with a scratch win: the maps are in different basins
    column_basis_slack: float = 1.0  # a forced base this far above the table-only base
    two_position: float = 0.25  # map units between a point's places in near-equal maps of one basin


THRESHOLDS = Thresholds()


def flags(d: dict[str, Any], t: Thresholds = THRESHOLDS) -> list[str]:
    """Warnings for one step's recorded diagnostics."""
    out = []
    if new := d.get("newly_disconnected"):
        out.append(f"{len(new)} newly disconnected")
    far = [m for m in d.get("moved_far", []) if m["distance"] > t.moved_far]
    if len(far) >= t.moved_far_count:
        out.append(f"{len(far)} points moved > {t.moved_far}")
    rise = d.get("stress_per_term_change")
    if rise is not None and rise > t.stress_jump:
        out.append(f"stress per titre +{rise:.0%}")
    gap = d.get("incremental_minus_scratch_relative")
    if gap is not None and gap > t.scratch_beats_incremental:
        # Incremental below scratch is normal (it starts from a good map). The reverse means the
        # carried-forward layout is stuck in a worse basin.
        rmsd = d.get("incremental_vs_scratch_rmsd", 0.0)
        basin = f", different basin (RMSD {rmsd:.2f})" if rmsd > t.basin_rmsd else ""
        out.append(f"scratch beat incremental by {gap:.1%}{basin}")
    elif gap is not None and abs(gap) < t.near_tie:
        rmsd = d.get("incremental_vs_scratch_rmsd", 0.0)
        if rmsd > t.near_tie_rmsd:  # measured only: the rule stays ae's, incremental <= scratch
            out.append(
                f"near tie: incremental {gap:+.3%} vs scratch, maps differ (RMSD {rmsd:.2f})"
            )
    slack = [s for s in d.get("column_basis_slack", []) if s["slack"] >= t.column_basis_slack]
    if slack:
        out.append(f"{len(slack)} sera with column-basis slack ≥ {t.column_basis_slack}")
    two = [x for x in d.get("two_position_points", []) if x["max_distance"] > t.two_position]
    if two:
        top = max(two, key=lambda x: x["max_distance"])
        out.append(
            f"{len(two)} point(s) with two near-equal positions "
            f"(largest {top['point']}: {top['max_distance']:.2f} apart)"
        )
    if trapped := d.get("trapped"):  # after the core's trapped-point loop, any left is a problem
        out.append(f"{trapped} trapped")
    if new_control := d.get("control_flags"):  # already only the ones this step completes
        out.append(f"{len(new_control)} new control-chart flags")
    for g in d.get("group_moves", []):  # a group move changed the map: say so, one flag each
        if g["kept"]:
            # Sarah, 26 Sep 2026: groups may mix antigens and sera, but a mixed one is flagged as
            # such: a serum carried along by antigens whose titres to it are being fitted.
            mixed = f"MIXED ({g['antigens']} antigens, {g['sera']} sera) " if g.get("mixed") else ""
            out.append(
                f"{mixed}group of {g['size']} moved {g['distance']:.2f} "
                f"(stress {g['stress_after'] - g['stress_before']:+.2f})"
            )
    if single := _single_threaded(d.get("threads", {})):
        # A relax or grid test that ran on one thread where more CPUs were free: a slow step,
        # usually an inherited OMP_NUM_THREADS=1 (measured on an HPC: 7.2 s instead of 0.95 s).
        out.append("single-threaded with CPUs free: " + ", ".join(single))
    return out  # hemisphering is listed in the details but not flagged: most maps have some


def _single_threaded(threads: dict[str, dict]) -> list[str]:
    """`<map> <stage> (N CPUs)` for each stage that ran on one thread with more CPUs free."""
    out = []
    for kind, stages in threads.items():
        runs = [("relax", r) for r in stages["relax"]] + [("trapped", stages["trapped"])]
        out += [f"{kind} {stage} ({r['cpus']} CPUs)" for stage, r in runs if _wasted(r)]
    return out


def _wasted(run: dict) -> bool:
    return bool(run["threads"] == 1 and run["cpus"] > 1)


def run_threads(by_map: dict[str, dict | None]) -> dict[str, Any]:
    """`{"threads": {map: {"relax": [...], "trapped": {...}}}}` for the maps that recorded
    them; empty when none did (the stand-in optimiser), so old and stub steps read the same."""
    recorded = {kind: t for kind, t in by_map.items() if t is not None}
    return {"threads": recorded} if recorded else {}


def _cell_readings(chart: Chart, i: int, j: int) -> list[Titre]:
    """One cell's readings, one per layer (table) that has it, in table order."""
    return [layer[(i, j)] for layer in chart.titres.layers or [] if (i, j) in layer]


def _dropped_cells(chart: Chart, dropped: list[tuple[int, int, str]]) -> list[dict]:
    """Cells the layer merge turned into `*` although they have readings, and why.

    `chart` must be the chart the merge report's indices belong to -- the MERGED chart, before
    `[[select.remove]]` took points out of it (see `step_diagnostics`'s `merged`).
    """
    return [
        {
            "cell": f"{_names(chart, [i])[0]} × {_names(chart, [chart.n_antigens + j])[0]}",
            "readings": [str(t) for t in _cell_readings(chart, i, j)],
            "outcome": outcome,
        }
        for i, j, outcome in dropped
    ]


def _on_removed_points(cells: list[dict], chosen: Chart) -> int:
    """How many of those cells name a point the finished map does not contain.

    A round merge removes points AFTER the layer merge (af.chain.roundmerge), so the merge can drop
    a cell sitting on a point a `[[select.remove]]` rule then removed. Q436 (Sarah, 5 Dec 2026):
    name such a cell from the merged chart rather than hide or re-index it -- so the record can
    name a point the map does not contain, and this counts how often it does.

    Non-zero is not an error, but it IS the case to look at: the record then describes a reading
    that was dropped from a map the point is not in. Across every published record on this machine
    at the time of writing it was 0 (notes/chains/STATUS.md, 5 Dec 2026) -- a fact about that data,
    not a guarantee about the code, which is why it is counted rather than asserted.

    Compared by designation, so a removed point whose designation another point also carries is not
    counted; the count is a floor, which is the safe direction for something meant to draw the eye.
    """
    present = {p.designation() for p in chosen.antigens} | {s.designation() for s in chosen.sera}
    n = 0
    for cell in cells:
        antigen, _, serum = str(cell["cell"]).partition(" × ")
        for text, prefix in ((antigen, "AG "), (serum, "SR ")):
            if text.removeprefix(prefix).strip() not in present:
                n += 1
                break
    return n


# hicontrol (af.chart.control) on the series of readings of a cell across tables. Measurement
# only (Sarah, Q64, 26 Sep 2026: "just measure at present, keep sd_limit"): nothing here changes
# a titre. As in hicontrol's ref_panel_plot: centre = median, threshold = 1 log2 unit.
CONTROL_MIN_N = 5
# Trend 4 and alternation 10 compare successive readings exactly; continuous titres (off the
# two-fold series, e.g. HINT) almost never tie, so these fire by chance there (CONTROL-VS-SD.md).
EXACT_COMPARISON_RULES = (5, 6)  # indices into control.RULE_NAMES: "alt 10", "trend 4"
# Rules that flag single readings ("1 >=3", "2/3 >=2", "diff of 3") are new whenever their count
# rises: each new outlier is news. Run rules are new only when they first fire for the cell, or a
# run that grows by one point would be reported again at every step.
POINT_RULES = (0, 1, 7)


def _two_fold(t: Titre) -> bool:
    return t.type != TitreType.REGULAR or math.log2(t.value / 10).is_integer()


def _rules_firing(series: list[Titre], skip: tuple[int, ...]) -> dict[int, int]:
    dat = control.log_num([str(t) for t in series])
    finite = [v for v in dat if not math.isnan(v)]
    result = control.hi_rules(dat, statistics.median(finite) if finite else 0.0, 1.0)
    return {k: c for k, c in enumerate(result.counts) if c and k not in skip}


def control_flags(chart: Chart, min_n: int = CONTROL_MIN_N) -> list[dict]:
    """Control-chart rules this step's table newly completes: fired on the cell's series with
    the new table's reading, not without it. Each flag is reported once, where it appears."""
    layers = chart.titres.layers or []
    if len(layers) < 2:
        return []
    out = []
    for i, j in sorted(layers[-1]):
        series = _cell_readings(chart, i, j)
        if len(series) < min_n:
            continue
        continuous = not all(_two_fold(t) for t in series)
        skip = EXACT_COMPARISON_RULES if continuous else ()
        now = _rules_firing(series, skip)
        before = _rules_firing(series[:-1], skip) if len(series) - 1 >= min_n else {}
        new = [
            k
            for k, count in now.items()
            if k not in before or (k in POINT_RULES and count > before[k])
        ]
        for k in sorted(new):
            out.append(
                {
                    "rule": control.RULE_NAMES[k],
                    "cell": f"{_names(chart, [i])[0]} × {_names(chart, [chart.n_antigens + j])[0]}",
                    "readings": [str(t) for t in series],
                    "continuous": continuous,
                }
            )
    return out


def group_moves(chart: Chart, groups: list[dict] | None) -> list[dict]:
    """The trapped loop's group moves (`move_groups`), in reader's terms: which points, how far
    they moved together, and what it did to the stress. Kept moves changed the map. The
    composition is the optimiser's (`GroupMove`), not recounted here."""
    return [
        {
            "size": len(g["members"]),
            "antigens": g["n_antigens"],
            "sera": g["n_sera"],
            "mixed": g["mixed"],
            "distance": math.hypot(*g["shift"]),
            "shift": g["shift"],
            "stress_before": g["stress_before"],
            "stress_after": g["stress_after"],
            "kept": g["kept"],
            "points": _names(chart, g["members"]),
        }
        for g in groups or []
    ]


def _names(chart: Chart, points: Any) -> list[str]:
    out = []
    for p in points:
        p = int(p)
        if p < chart.n_antigens:
            out.append("AG " + chart.antigens[p].designation())
        else:
            out.append("SR " + chart.sera[p - chart.n_antigens].designation())
    return out


def two_position_points(chart: Chart, maps: list[dict]) -> dict[str, Any]:
    """Points placed more than RECORD_TWO_POSITION apart between the best map and other maps of
    the SAME basin with near-equal stress: their titres leave them two places, and another
    compiler, BLAS or start can pick the other one. The best map has had the trapped-point pass
    and the others have not, so a point that pass moved shows here too (it has another nearby
    place, by definition)."""
    ordered = sorted(maps, key=lambda m: m["stress"])
    best = ordered[0]
    window = NEAR_BEST * abs(best["stress"])
    compared = 0
    found: dict[int, tuple[int, float]] = {}
    for m in ordered[1:NEAR_BEST_LIMIT]:
        if m["stress"] - best["stress"] > window:
            break
        fit = procrustes(best["layout"], m["layout"])
        if fit.rmsd > SAME_BASIN_RMSD:
            continue
        compared += 1
        dist = np.nan_to_num(fit.distances)
        for p in np.nonzero(dist > RECORD_TWO_POSITION)[0]:
            n, far = found.get(int(p), (0, 0.0))
            found[int(p)] = (n + 1, max(far, float(dist[p])))
    order = sorted(found, key=lambda p: -found[p][1])
    return {
        "near_best_maps": compared,
        "two_position_points": [
            {"point": name, "max_distance": found[p][1], "maps": found[p][0]}
            for name, p in zip(_names(chart, order), order, strict=True)
        ],
    }


def previous_in_current(previous: Chart, current: Chart) -> np.ndarray:
    """Index in `current` of each point of `previous` (the merge keeps previous indexes)."""
    return np.concatenate(
        [np.arange(previous.n_antigens), current.n_antigens + np.arange(previous.n_sera)]
    )


def n_stress_terms(arrays: dict) -> int:
    n_ag = arrays["titre_type"].shape[0]
    kinds = [1, 2, 4] if arrays.get("dodgy_is_regular") else [1, 2]
    use = np.isin(arrays["titre_type"], kinds)
    use &= ~arrays["disconnected"][:n_ag, None] & ~arrays["disconnected"][None, n_ag:]
    return int(use.sum())


def step_diagnostics(
    chosen: Chart,
    previous: Chart | None,
    incremental: Chart | None,
    scratch: Chart | None,
    arrays: dict | None,
    optimiser: Any,
    cfg: Any,
    report: Any = None,
    merged: Chart | None = None,
) -> dict:
    """The step's diagnostics. `merged` is the chart the `report`'s point indices belong to, which
    differs from `chosen` only for a round merge, where `[[select.remove]]` runs after the layer
    merge; every other caller leaves it unset and the indices are `chosen`'s own."""
    d: dict[str, Any] = {"antigens": chosen.n_antigens, "sera": chosen.n_sera}
    best = chosen.best()
    if arrays is not None:
        _disconnection(d, chosen, previous, arrays)
    if previous is not None:
        _movement(d, chosen, previous, cfg)
    if incremental is not None and scratch is not None:
        si, ss = incremental.best().stress_value, scratch.best().stress_value
        d["incremental_minus_scratch_relative"] = (si - ss) / ss
        d["incremental_vs_scratch_rmsd"] = procrustes(
            incremental.best().layout, scratch.best().layout
        ).rmsd
    if report is not None:
        # the report's indices are the merged chart's, which is `chosen` unless points were removed
        # after the merge (`merged`); naming them from `chosen` ran off the end of a 10-serum
        # removal and mis-named smaller ones silently
        named = merged if merged is not None else chosen
        slack = {int(k): v for k, v in report.column_basis_slack.items() if v >= RECORD_SLACK}
        names = _names(named, [named.n_antigens + j for j in slack])
        d["column_basis_slack"] = [
            {"serum": n, "slack": slack[j]} for j, n in zip(slack, names, strict=True)
        ]
        d["sd_too_big_cells"] = report.outcomes.get("sd-too-big", 0)
        d["dropped_cells"] = _dropped_cells(named, report.dropped)
        if named is not chosen:
            d["dropped_cells_on_removed_points"] = _on_removed_points(d["dropped_cells"], chosen)
            d["column_basis_slack_on_removed_sera"] = sum(
                1 for e in d["column_basis_slack"]
                if str(e["serum"]).removeprefix("SR ").strip()
                not in {s.designation() for s in chosen.sera}
            )  # fmt: skip
        if not report.copied_references:  # a skipped table adds no layer, so no new readings
            d["control_flags"] = control_flags(chosen)
    if optimiser is not None and arrays is not None and cfg.options.grid_test:
        gt = optimiser.grid_test(best.layout, arrays)
        d["grid_test"] = [{**g, "name": _names(chosen, [g["point"]])[0]} for g in gt]
        d["trapped"] = sum(1 for g in gt if g["diagnosis"] == "trapped")
        d["hemisphering"] = sum(1 for g in gt if g["diagnosis"] == "hemisphering")
    return d


def _disconnection(d: dict, chosen: Chart, previous: Chart | None, arrays: dict) -> None:
    terms = n_stress_terms(arrays)
    d["stress_terms"] = terms
    d["stress_per_term"] = chosen.best().stress_value / terms if terms else None
    disc = np.nonzero(arrays["disconnected"])[0]
    d["disconnected"] = _names(chosen, disc)
    if previous is not None:
        was = previous_in_current(previous, chosen)[list(previous.best().disconnected)]
        d["newly_disconnected"] = _names(chosen, [p for p in disc if p not in set(was)])


def _movement(d: dict, chosen: Chart, previous: Chart, cfg: Any) -> None:
    """Procrustes to the previous step over common points; points that moved; stress change."""
    best, prev_best = chosen.best(), previous.best()
    a = np.full_like(best.layout, np.nan)
    a[previous_in_current(previous, chosen)] = prev_best.layout
    fit = procrustes(a, best.layout)
    d["procrustes_to_previous_rmsd"] = fit.rmsd
    moved = np.nonzero(np.nan_to_num(fit.distances) > RECORD_MOVED)[0]
    order = moved[np.argsort(-fit.distances[moved])]
    d["moved_far"] = [
        {"point": n, "distance": float(fit.distances[p])}
        for n, p in zip(_names(chosen, order), order, strict=True)
    ]
    if d.get("stress_per_term") is not None:
        prev_arrays = previous.optimiser_arrays(
            cfg.options.minimum_column_basis, disconnect_threshold=cfg.options.disconnect_threshold
        )
        pt = n_stress_terms(prev_arrays)
        if pt and prev_best.stress_value:
            d["stress_per_term_change"] = d["stress_per_term"] / (prev_best.stress_value / pt) - 1
