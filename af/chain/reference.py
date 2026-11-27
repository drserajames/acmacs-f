"""A finished map measured against a reference map of the same data (e.g. a previous round's).

Sarah, 1 Oct 2026: maps are built from scratch and their differences from the reference are
DECLARED, not engineered away. Two questions with different answers, reported together:

composition  which points the two maps share: staged identity matching (exact; place
             punctuation; place respelled; passage date dropped; name only), Jaccard over
             antigens and sera.
basin        did the search find the best layout? Both stresses are measured on THIS map's
             chart: its own (published) stress, and a "seeded" one, relaxed from the reference's
             coordinates for every point that pairs. A map above the seeded stress is not the
             lowest-stress layout found, and the points placed most differently say where
             (search, not data: both fit the same titres). The points that do not pair are
             placed two ways, and the lower stress is the one reported, its placement named:
               random      the best of N starts with them at random, from the reference's
                           projection #0 (the only placement before 12 Oct 2026);
               map-fitted  one relax with them at this map's own positions, carried into the
                           reference's frame by a rigid fit over the paired points, from the
                           reference's lowest-stress projection (a hand-moved #0 is not a
                           minimum). Randomly placed points can be trapped, which made the random
                           figure a weak bound and once reversed its sign (06, 08: 11-12 Oct).

The seeded relax is a measurement only: nothing derived from the reference enters the map.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from af.chain.seed import lowest_stress_index, seed_projection
from af.chart.model import Chart
from af.chart.procrustes import procrustes

LISTED = 50  # one-side points listed by name (all are counted)
MOVERS = 20  # points listed by how far apart they sit in the two layouts
GROUP_FROM = 1.0  # points further apart than this are grouped (map units)
GROUP_LINK = 1.0  # two such points are linked when this close in the map AND displaced this alike
GROUPS = 8  # groups described, largest first (all are counted)
FAR = 5.0  # every point further apart than this is listed with its group
BASIN_METHOD = "random+map-fitted"  # recorded with each check; "random" before 12 Oct 2026
BASIN_PROJECTION = None  # seeded_relax: random from #0, map-fitted from the lowest stress
# THIS map's projection, the one measured: #0, the map a chain draws and continues (the engine
# starts the next step from merged.projections[0]). Not best(): after an adopt, #0 is the adopted
# map by decision and the target's own basins follow it, sometimes lower; a check of best() would
# measure a map nobody draws.
DRAWN = 0
CHOOSE = ("stress", "fidelity")  # seeded_relax: how the kept placement is chosen
LABS = r"^(NIID|VIDRL|CDC|CNIC|CRICK)\s+"  # af keeps the lab's serum-id prefix; others may not


def _bare(name: str) -> str:
    """The place without punctuation: 'NIIGATA C' and 'NIIGATA-C' are one place."""
    p = name.split("/")
    return "/".join([p[0], re.sub(r"[^A-Z0-9]", "", p[1].upper()), *p[2:]]) if len(p) > 2 else name


def _respelled(name: str) -> tuple[str, str]:
    """Type and everything after the place: the place itself respelled (SAINT/ST)."""
    p = name.split("/")
    return (p[0], "/".join(p[2:]))


def _undated(passage: str) -> str:
    return re.sub(r" \((\d{4}-\d\d-\d\d|\d\d/\d\d/\d{4})\)", "", passage)


def _sid(serum_id: str) -> str:
    return re.sub(LABS, "", serum_id.upper()).replace(" ", "")


def _ag(name_of: Callable[[str], Any], passage_of: Callable[[str], str] | None) -> Callable:
    """An antigen identity key: the name as `name_of` reduces it, then the passage (or not)."""

    def key(a: Any) -> tuple:
        base = (name_of(a.name), a.reassortant, tuple(a.annotations))
        return base if passage_of is None else (*base, passage_of(a.passage))

    return key


def _same(x: str) -> str:
    return x


ANTIGEN_STAGES: tuple[tuple[str, Callable[[Any], tuple]], ...] = (
    ("exact", _ag(_same, _same)),
    ("place punctuation", _ag(_bare, _same)),
    ("place respelled", _ag(_respelled, _same)),
    ("passage date", _ag(_same, _undated)),
    ("name only", _ag(_same, None)),
    ("place punctuation, name only", _ag(_bare, None)),
)
SERUM_STAGES: tuple[tuple[str, Callable[[Any], tuple]], ...] = (
    ("serum id", lambda s: (s.serum_id,)),
    ("serum id without lab", lambda s: (s.name, _sid(s.serum_id))),
    ("place punctuation", lambda s: (_bare(s.name), _sid(s.serum_id))),
    ("name only", lambda s: (s.name, s.reassortant, tuple(s.annotations))),
)


def staged_pairs(
    ours: Sequence[Any], theirs: Sequence[Any], stages: Sequence[tuple[str, Callable]]
) -> tuple[dict[int, int], dict[str, int]]:
    """ours index -> theirs index, in our index order; at each stage only keys unique on BOTH
    sides pair. The order matters downstream (the points a comparison walks, which of two equal
    groups is listed first), so it never comes from iterating a set of strings, whose order
    changes from one Python process to the next."""
    pairs: dict[int, int] = {}
    by_stage: dict[str, int] = {}
    for label, key in stages:
        used = set(pairs.values())
        lo = [i for i in range(len(ours)) if i not in pairs]
        lr = [j for j in range(len(theirs)) if j not in used]
        ca, cb = Counter(key(ours[i]) for i in lo), Counter(key(theirs[j]) for j in lr)
        a = {key(ours[i]): i for i in lo if ca[key(ours[i])] == 1}
        b = {key(theirs[j]): j for j in lr if cb[key(theirs[j])] == 1}
        new = {a[k]: b[k] for k in a if k in b}
        pairs.update(new)
        by_stage[label] = len(new)
    return dict(sorted(pairs.items())), by_stage


def composition(chart: Chart, ref: Chart) -> dict[str, Any]:
    ag, ag_stages = staged_pairs(chart.antigens, ref.antigens, ANTIGEN_STAGES)
    sr, sr_stages = staged_pairs(chart.sera, ref.sera, SERUM_STAGES)
    matched = len(ag) + len(sr)
    union = chart.n_points + ref.n_points - matched
    ag_ref, sr_ref = set(ag.values()), set(sr.values())

    def side(points: Sequence[Any], keep: Callable[[int], bool]) -> dict[str, Any]:
        names = [p.designation() for i, p in enumerate(points) if keep(i)]
        return {"count": len(names), "listed": names[:LISTED]}

    return {
        "antigens": {"map": chart.n_antigens, "reference": ref.n_antigens, "matched": len(ag)},
        "sera": {"map": chart.n_sera, "reference": ref.n_sera, "matched": len(sr)},
        "jaccard": matched / union if union else 1.0,
        "matched_by_stage": {"antigens": ag_stages, "sera": sr_stages},
        "map_only": {
            "antigens": side(chart.antigens, lambda i: i not in ag),
            "sera": side(chart.sera, lambda i: i not in sr),
        },
        "reference_only": {
            "antigens": side(ref.antigens, lambda j: j not in ag_ref),
            "sera": side(ref.sera, lambda j: j not in sr_ref),
        },
        "_pairs": (ag, sr),  # for the basin measurement; dropped before recording
    }


def _seeded_start(
    chart: Chart,
    ref_layout: np.ndarray,
    pairs: tuple[dict[int, int], dict[int, int]],
    n_ref_ag: int,
) -> np.ndarray:
    """The reference's coordinates for every point that pairs; NaN for the rest."""
    start = np.full((chart.n_points, ref_layout.shape[1]), np.nan)
    ag, sr = pairs
    for i, j in ag.items():
        start[i] = ref_layout[j]
    for i, j in sr.items():
        start[chart.n_antigens + i] = ref_layout[n_ref_ag + j]
    return start


def _map_fitted(start: np.ndarray, layout: np.ndarray) -> tuple[np.ndarray, int] | None:
    """`start` with its NaN rows filled from this map's `layout`, rigidly fitted onto the paired
    rows; None when too few points pair to fit."""
    try:
        fit = procrustes(start, layout)
    except ValueError:
        return None
    fill = np.isnan(start).any(axis=1) & np.isfinite(layout).all(axis=1)
    out = start.copy()
    out[fill] = fit.apply(layout[fill])
    return out, int(fill.sum())


@dataclass(frozen=True)
class Seeded:
    """The lowest layout the reference's coordinates reach on this map's problem (seeded_relax)."""

    problem: Any  # af.map.optimise.MapProblem: this map's chart, under the arithmetic asked for
    layout: np.ndarray  # this map's own (published) layout
    own: float  # its stress in `problem`
    placement: str  # "random" or "map-fitted": the placement of the unpaired points that won
    tried: dict[str, dict[str, Any]]  # each placement tried, with its seeded stress
    best: Any  # the lower placement's projection (layout, stress)


def seeded_relax(
    chart: Chart,
    ref: Chart,
    pairs: tuple[dict[int, int], dict[int, int]],
    *,
    starts: int,
    seed: int,
    numerics: str,
    threads: int = 0,
    projection: int | None,
    choose: str,
) -> Seeded:
    """The reference's coordinates for every point that pairs, relaxed on THIS map's chart, the
    unpaired points placed both ways (module docstring), one kept. `basin` measures with it;
    af.chain.adopt --seeded-from publishes its layout, so the two are one computation.

    `numerics` is the optimiser arithmetic to measure under (`af.map.optimise.NUMERICS_OFFERED`):
    the one the map was made with, so the seeded stress and the map's are of one kind.

    `projection` is which of the reference's projections seeds. It is required, so every
    caller states it:
      None  the reference check's rule (module docstring): random from #0, map-fitted from the
            lowest-stress projection. Q381a (26 Nov 2026) showed what this does to an adopt: on
            a reference whose #0 is hand-moved, the two placements start from DIFFERENT maps,
            and the map-fitted one starts from a map the report never drew.
      int   both placements seed from that projection (af.chain.adopt: the map that was drawn).
    `choose` is which placement is kept, and it must be stated too:
      "stress"    the lower stress (a tie keeps random). That is a basin's question: how low can
                  the reference's arrangement go on this problem?
      "fidelity"  the one whose paired points sit closer to the seeding projection after a rigid
                  fit (RMSD; a tie keeps random). That is an adopt's purpose: stay near the map
                  that was drawn. Q381a: a hand-moved map relaxed to a higher stress than the
                  collapsed projection of the same map, so choosing by stress was bound to pick
                  the wrong one. Both stresses are recorded either way, and the RMSDs with it."""
    if choose not in CHOOSE:
        raise ValueError(f"choose must be one of {CHOOSE}, not {choose!r}")
    if projection is not None:
        seed_projection(ref, projection)  # refuses one the reference does not hold
    from af.map.optimise import MapProblem, relax, stress

    proj = seed_projection(chart, DRAWN)  # this map as drawn: its problem, own stress and layout
    arrays = chart.optimiser_arrays(proj.minimum_column_basis, projection=proj)
    problem = MapProblem(
        titre_value=arrays["titre_value"],
        titre_type=arrays["titre_type"],
        column_bases=np.asarray(arrays["column_bases"], dtype=float),
        disconnected=arrays["disconnected"],
        dodgy_is_regular=bool(arrays.get("dodgy_is_regular", False)),
        avidity_adjust=arrays.get("avidity_adjust"),
        unmovable=arrays.get("unmovable"),
        numerics=numerics,
    )
    layout = np.asarray(proj.layout)
    own = float(stress(problem, layout))
    tried: dict[str, dict[str, Any]] = {}
    found: dict[str, Any] = {}

    r = 0 if projection is None else projection
    start = _seeded_start(chart, np.asarray(ref.projections[r].layout), pairs, ref.n_antigens)
    result = relax(problem, n_starts=starts, seed=seed, start_layout=start, threads=threads)
    seeded_points = int(np.isfinite(start).all(axis=1).sum())
    tried["random"] = {"reference_projection": r, "starts": starts, "seeded_points": seeded_points}
    found["random"] = result.projections[0]

    if projection is None:
        lowest = lowest_stress_index(ref)  # the same projection best() is, by af.chain.seed's rule
        k = 0 if lowest is None else lowest
    else:
        k = projection
    fitted = _map_fitted(
        _seeded_start(chart, np.asarray(ref.projections[k].layout), pairs, ref.n_antigens), layout
    )
    if fitted is not None:
        result = relax(problem, n_starts=1, seed=seed, start_layout=fitted[0], threads=threads)
        tried["map-fitted"] = {
            "reference_projection": k,
            "starts": 1,
            "seeded_points": int(np.isfinite(fitted[0]).all(axis=1).sum()) - fitted[1],
            "placed_from_map": fitted[1],
        }
        found["map-fitted"] = result.projections[0]
    for name, p in found.items():
        tried[name] |= {"seeded_stress": float(p.stress), "seeded_minus_map": float(p.stress) - own}
    if choose == "stress":
        # a basin's question: the lower stress; a tie keeps random, the only placement before
        placement = min(found, key=lambda n: (found[n].stress, n != "random"))
    else:
        # an adopt's purpose: the placement nearer the map that seeded it. The lower stress is
        # NOT the criterion here, because a hand-moved map relaxes to a higher stress than a
        # collapsed one (Q381a), so a stress rule always walks away from the drawn map.
        seeding = _seeded_start(chart, np.asarray(ref.projections[r].layout), pairs, ref.n_antigens)
        for name, p in found.items():
            tried[name]["fidelity_rmsd"] = fidelity(seeding, np.asarray(p.layout))
        placement = min(found, key=lambda n: (tried[n]["fidelity_rmsd"], n != "random"))
    return Seeded(problem, layout, own, placement, tried, found[placement])


def seeded_start(
    chart: Chart, ref: Chart, projection: int, pairs: tuple[dict[int, int], dict[int, int]]
) -> np.ndarray:
    """Reference projection `projection` in this chart's point order, NaN where none pairs."""
    layout = np.asarray(seed_projection(ref, projection).layout)
    return _seeded_start(chart, layout, pairs, ref.n_antigens)


def fidelity(seeding: np.ndarray, relaxed: np.ndarray) -> float:
    """RMSD of the seeded points (finite rows of `seeding`) between the seeding layout and the
    relaxed one, after a rigid fit (reflection allowed, as for every map comparison here)."""
    keep = np.isfinite(seeding).all(axis=1)
    return float(procrustes(seeding[keep], relaxed[keep]).rmsd)


def basin(
    chart: Chart,
    ref: Chart,
    pairs: tuple[dict[int, int], dict[int, int]],
    *,
    starts: int,
    seed: int,
    numerics: str,
    threads: int = 0,
) -> dict[str, Any]:
    """Did the search find the best layout? `seeded_relax`, and how far its layout sits from this
    map's (module docstring)."""
    # Stated, not inherited (00-v22, 27 Nov 2026): a basin seeds by the reference check's own
    # rule (random from #0, map-fitted from the lowest-stress projection) and keeps the lower
    # stress. Whether it should seed from #0 alone is being measured, not assumed.
    s = seeded_relax(
        chart, ref, pairs, starts=starts, seed=seed, numerics=numerics, threads=threads,
        projection=BASIN_PROJECTION, choose="stress",
    )  # fmt: skip
    layout, own, tried, placement, best = s.layout, s.own, s.tried, s.placement, s.best
    fit = procrustes(layout, np.asarray(best.layout))
    dist = np.nan_to_num(fit.distances)
    order = np.argsort(-dist)[:MOVERS]
    names = _point_names(chart, [int(p) for p in order])
    every = np.arange(chart.n_points)
    grouped = moved_groups(chart, every, layout, fit.apply(np.asarray(best.layout)))
    seeded = float(best.stress)
    return {
        "method": BASIN_METHOD,
        "placement": placement,
        "placements": tried,
        "starts": tried[placement]["starts"],
        "seeded_points": tried[placement]["seeded_points"],
        "points": chart.n_points,
        "map_stress": own,
        "seeded_stress": seeded,
        "seeded_minus_map": seeded - own,
        "relative": (seeded - own) / own if own else 0.0,
        "rmsd": float(fit.rmsd),
        "apart_over_0_5": int((dist > 0.5).sum()),
        "apart_over_1": int((dist > 1.0).sum()),
        "movers": [
            {"point": n, "distance": float(dist[p])} for n, p in zip(names, order, strict=True)
        ],
        "moved": grouped,
    }


def _point_names(chart: Chart, points: Sequence[int]) -> list[str]:
    return [
        chart.antigens[p].designation()
        if p < chart.n_antigens
        else "SR " + chart.sera[p - chart.n_antigens].designation()
        for p in points
    ]


def _year(chart: Chart, p: int) -> str:
    """An antigen's year from its recorded date (not its name); sera and undated points: '?'."""
    if p < chart.n_antigens:
        date = chart.antigens[p].date
        if len(date) >= 4 and date[:4].isdigit():
            return date[:4]
    return "?"


def moved_groups(
    chart: Chart, points: np.ndarray, layout: np.ndarray, fitted: np.ndarray
) -> dict[str, Any]:
    """Where two layouts of the same points differ, and whether the differences are GROUPS.

    `points` are chart indices, `layout` this map's rows for them and `fitted` the other layout's,
    already Procrustes-fitted onto it. Points further apart than GROUP_FROM are linked when they
    are within GROUP_LINK of each other in this map AND moved alike (displacements within
    GROUP_LINK); connected points form a group. A group's spread is the mean distance of its
    members' displacements from the group's mean: small means a block carried elsewhere, large a
    loose chain of neighbours.
    """
    ok = np.isfinite(layout).all(axis=1) & np.isfinite(fitted).all(axis=1)
    dist = np.where(ok, np.linalg.norm(np.nan_to_num(layout - fitted), axis=1), 0.0)
    disp = np.nan_to_num(layout - fitted)
    far = np.nonzero(dist > GROUP_FROM)[0]
    parent = list(range(len(far)))

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    if len(far):
        pos, dis = layout[far], disp[far]
        for x in range(len(far)):
            near = np.nonzero(
                (np.linalg.norm(pos[x + 1 :] - pos[x], axis=1) <= GROUP_LINK)
                & (np.linalg.norm(dis[x + 1 :] - dis[x], axis=1) <= GROUP_LINK)
            )[0]
            for y in near + x + 1:
                parent[root(x)] = root(int(y))
    members: dict[int, list[int]] = {}
    for x in range(len(far)):
        members.setdefault(root(x), []).append(int(far[x]))
    # largest first; of equal size the one moved furthest, then the lowest chart index: a fixed
    # order, so the groups listed are the same ones on every run
    ordered = sorted(
        members.values(),
        key=lambda g: (-len(g), -float(np.linalg.norm(disp[g].mean(axis=0))), int(points[g[0]])),
    )
    group_of = {k: n for n, g in enumerate(ordered, start=1) for k in g}

    def describe(n: int, g: list[int]) -> dict[str, Any]:
        mean = disp[g].mean(axis=0)
        years = Counter(_year(chart, int(points[k])) for k in g)
        return {
            "group": n,
            "size": len(g),
            "mean_shift": float(np.linalg.norm(mean)),
            "spread": float(np.linalg.norm(disp[g] - mean, axis=1).mean()),
            "years": dict(sorted(years.items())),
            "points": _point_names(chart, [int(points[k]) for k in g]),
        }

    far_list = sorted((int(k) for k in far if dist[k] > FAR), key=lambda k: -dist[k])
    return {
        "compared": int(ok.sum()),
        "apart_over_0_5": int((dist > 0.5).sum()),
        "apart_over_1": int((dist > 1.0).sum()),
        "apart_over_2": int((dist > 2.0).sum()),
        "apart_over_5": int((dist > FAR).sum()),
        "n_groups": len(ordered),
        "group_sizes": [len(g) for g in ordered],
        "groups": [describe(n, g) for n, g in enumerate(ordered[:GROUPS], start=1)],
        "far": [
            {"point": name, "distance": float(dist[k]), "group": group_of[k]}
            for name, k in zip(
                _point_names(chart, [int(points[k]) for k in far_list]), far_list, strict=True
            )
        ],
    }


def shipped(chart: Chart, ref: Chart, pairs: tuple[dict[int, int], dict[int, int]]) -> dict:
    """This map against the reference's OWN layout, over the points that pair, no relaxation:
    what a reader comparing the two maps sees."""
    ag, sr = pairs
    mine = [*ag, *(chart.n_antigens + i for i in sr)]
    theirs = [*ag.values(), *(ref.n_antigens + j for j in sr.values())]
    a = np.asarray(seed_projection(chart, DRAWN).layout)[mine]  # both maps as drawn
    b = np.asarray(seed_projection(ref, 0).layout)[theirs]
    fit = procrustes(a, b)
    return {"rmsd": float(fit.rmsd), **moved_groups(chart, np.asarray(mine), a, fit.apply(b))}


def reference_check(
    chart: Chart, ref: Chart, *, starts: int, seed: int, numerics: str, threads: int = 0
) -> dict[str, Any]:
    comp = composition(chart, ref)
    pairs = comp.pop("_pairs")
    return {
        "composition": comp,
        "shipped": shipped(chart, ref, pairs),
        "basin": basin(
            chart, ref, pairs, starts=starts, seed=seed, numerics=numerics, threads=threads
        ),
    }


def _groups_sentence(m: dict[str, Any]) -> str:
    if not m["n_groups"]:
        return "no point is more than 1 apart."
    head = "; ".join(
        f"{g['size']} moved {g['mean_shift']:.2f} (spread {g['spread']:.2f})"
        for g in m["groups"][:4]
    )
    return (
        f"the {m['apart_over_1']} points more than 1 apart form {m['n_groups']} group(s), largest:"
        f" {head}; {m['apart_over_5']} points are more than {FAR:g} apart."
    )


def _placed(b: dict[str, Any]) -> str:
    """How the points that do not pair were placed, and what the other placement reached."""
    tried = b.get("placements")
    if not tried:  # recorded before 12 Oct 2026: random placement only
        return f"the rest at random, best of {b['starts']}"
    if b["placement"] == "map-fitted":
        out = "the rest at this map's own positions fitted into the reference's frame, one relax"
    else:
        out = f"the rest at random, best of {b['starts']}"
    other = next((n for n in tried if n != b["placement"]), None)
    if other is not None:
        how = "at random" if other == "random" else "at this map's own positions"
        out += f"; with them {how} {tried[other]['seeded_stress']:.3f}"
    return out


def sentences(check: dict[str, Any], label: str) -> list[str]:
    """What the review says, in words, so no figure can be read without the others."""
    c, b = check["composition"], check["basin"]
    a, s = c["antigens"], c["sera"]
    here, there = c["map_only"]["antigens"]["count"], c["reference_only"]["antigens"]["count"]
    out = [
        f"Against {label}: antigens {a['map']} here, {a['reference']} there, {a['matched']} shared"
        f" ({here} only here, {there} only there); sera {s['map']} / {s['reference']},"
        f" {s['matched']} shared; Jaccard {c['jaccard']:.3f}. Jaccard says which points the maps"
        " share, not whether they sit alike."
    ]
    if (sh := check.get("shipped")) is not None:
        out.append(
            f"As drawn: against {label}'s own layout ({sh['compared']} shared points fitted, no"
            f" relaxation) the RMSD is {sh['rmsd']:.2f}; " + _groups_sentence(sh)
        )
    d, rel = b["seeded_minus_map"], b["relative"]
    where = (
        f"RMSD {b['rmsd']:.2f}; {b['apart_over_0_5']} points more than 0.5 apart,"
        f" {b['apart_over_1']} more than 1"
    )
    if d < -1e-6 * abs(b["map_stress"]):
        movers = ", ".join(f"{m['point']} {m['distance']:.2f}" for m in b["movers"][:8])
        out.append(
            f"Basin: this map is NOT the lowest-stress layout found. Relaxed from the reference's"
            f" positions ({b['seeded_points']} of {b['points']} points; {_placed(b)}),"
            f" the same titres reach {b['seeded_stress']:.3f}, {-d:.3f} ({-rel:.2%}) below this"
            f" map's {b['map_stress']:.3f}. {where}. Placed most differently: {movers}. The"
            f" cause is the search (which basin the starts reached), not the data."
        )
        if "moved" in b:
            out[-1] += " In groups: " + _groups_sentence(b["moved"])
    else:
        out.append(
            f"Basin: this map is at or below the layout relaxed from the reference's positions"
            f" ({b['seeded_points']} of {b['points']} points; {_placed(b)}): seeded"
            f" {b['seeded_stress']:.3f} vs {b['map_stress']:.3f} here ({d:+.3f}); {where}."
        )
    return out
