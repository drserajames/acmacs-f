"""Titre-table comparison: the table af built for a map against the shipped chart's table.

A map difference is either different data or a different method. The figure comparison
(:mod:`af.report.compare.maps`) cannot tell them apart, because a figure (an I7) carries no
titres. This compares the charts themselves, cell by cell, so a displacement can be traced to
the titres that moved it, or cleared of them.

**Rows are matched as shipped, bug for bug.** An antigen is keyed first on (name, annotations,
reassortant, passage) and a serum on (name, annotations, reassortant, serum id), exactly as the
chart holds them: the within-chart identity of :func:`af.chart.merge.antigen_key`, with nothing
normalised. This is a different job from the figure matcher (``maps.point_key``), which keys
drawn points (I7s carry no titres) and forgives spelling on purpose.

af writes some fields in its own convention where ae rewrote them (the lab's spelling of a place,
the lab's passage text, the lab's name before a serum id and as a serum annotation), so rows the
exact key leaves over go through **declared fallback tiers**, each counted (``matched_by``):
antigens by a lab sample id they share, then by isolation date; sera by serum id less the map's
lab token. Each tier keys on the name with spacing and punctuation dropped, the reassortant and
the annotations **raw** but for a lab-name token, so an annotation fault (a stray bracket) still
separates rows. A tier pairs only rows its key ties one-to-one; others are counted as ambiguous
and left unmatched. Unmatched rows are counted and listed, never dropped.

**Duplicated rows are matched as duplicates.** When one chart holds a key twice, its n-th
occurrence (in chart order) pairs with the other chart's n-th occurrence of the same key. Keys
held a different number of times on the two sides are listed, and the surplus rows count as
unmatched. Nothing is collapsed.

Every count states its unit. ``cells`` are (antigen row, serum column) positions of the dense
merged table; a cell is *present* when its titre is not ``*``. Cells of matched rows are
classed as:

- ``equal``: the same titre string;
- ``numeric``: both regular (or both dodgy), different value;
- ``threshold``: present on both sides, and the kind differs (``40`` / ``<10`` / ``>1280`` /
  ``~40``) or a threshold's value differs (``<10`` / ``<20``);
- ``ref_only`` / ``new_only``: present on one side, ``*`` on the other.

Cells in rows or columns that matched nothing are counted separately (``unmatched_rows``), as
they are a membership difference, not a titre one.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from af.chart.merge import antigen_key, serum_key
from af.chart.model import Antigen, Chart, Serum
from af.chart.titre import Titre, TitreType
from af.report.compare.maps import spelling_key

RowKey = tuple[Any, ...]

CELL_CLASSES = ("equal", "numeric", "threshold", "ref_only", "new_only")
LISTED = 50  # rows and cells listed per class in the record; the counts are always complete


def occurrence_keys(points: Sequence[Any], key: Callable[[Any], tuple]) -> list[RowKey]:
    """Each point's key with its occurrence number appended: (…key, n), n from 0 in chart order.

    That makes every row's key unique within its chart, so a duplicated point pairs with the
    other side's duplicate of the same rank instead of being collapsed or dropped."""
    seen: Counter[tuple] = Counter()
    out = []
    for p in points:
        k = key(p)
        out.append((*k, seen[k]))
        seen[k] += 1
    return out


def match_rows(
    ref: Sequence[Any], new: Sequence[Any], key: Callable[[Any], tuple]
) -> dict[str, Any]:
    """Pairs (ref index, new index) of rows with the same key and rank, and what is left over."""
    rk, nk = occurrence_keys(ref, key), occurrence_keys(new, key)
    new_at = {k: j for j, k in enumerate(nk)}
    pairs = [(i, new_at[k]) for i, k in enumerate(rk) if k in new_at]
    paired_new = {j for _, j in pairs}
    ref_count = Counter(key(p) for p in ref)
    new_count = Counter(key(p) for p in new)
    duplicated = sorted(
        (k for k in set(ref_count) | set(new_count) if max(ref_count[k], new_count[k]) > 1),
        key=repr,
    )
    return {
        "pairs": pairs,
        "ref_only": [i for i, k in enumerate(rk) if k not in new_at],
        "new_only": [j for j in range(len(nk)) if j not in paired_new],
        "duplicated": [
            {"key": list(k), "ref": ref_count[k], "new": new_count[k]} for k in duplicated
        ],
    }


KeysFn = Callable[[Any], list[tuple]]


def _without_lab(annotations: Sequence[str], lab: str) -> tuple[str, ...]:
    """Annotations less one that is the map's own lab name (af marks a lab's sera with it, ae
    does not); every other annotation kept raw, so bracket and spelling faults still separate."""
    return tuple(x for x in annotations if not lab or x.upper() != lab.upper())


def _id_without_lab(serum_id: str, lab: str) -> str:
    """A serum id less a leading token that is the map's lab (``NIID CELL NO.4`` -> ``CELL NO.4``),
    as :func:`af.report.compare.maps.drop_lab_token` does for figures."""
    head, _, rest = serum_id.partition(" ")
    return rest if lab and rest and head.upper() == lab.upper() else serum_id


def _base(p: Antigen | Serum, lab: str) -> tuple:
    return (spelling_key(p.name), p.reassortant, _without_lab(p.annotations, lab))


def lab_id_keys(lab: str) -> KeysFn:
    """Antigen tier 2: the lab's own sample id, one key per id the antigen carries."""
    return lambda a: [(*_base(a, lab), x) for x in a.lab_ids]


def date_keys(lab: str) -> KeysFn:
    """Antigen tier 3: the isolation date, for antigens with no lab id in common."""
    return lambda a: [(*_base(a, lab), a.date)] if a.date else []


def serum_id_keys(lab: str) -> KeysFn:
    """Serum tier 2: the serum id less the map's lab token."""
    return lambda s: [(*_base(s, lab), _id_without_lab(s.serum_id, lab))] if s.serum_id else []


def pair_unique(
    ref: Sequence[Any], new: Sequence[Any], ref_left: set[int], new_left: set[int], keys: KeysFn
) -> tuple[list[tuple[int, int]], int]:
    """Pairs of left-over rows that one fallback key ties together and nothing else does.

    A row pairs only when every key it shares leads to the same single partner, and that partner
    sees only it; otherwise both stay unmatched and are counted as ambiguous (rows, both sides).
    """
    by_ref: dict[tuple, list[int]] = defaultdict(list)
    by_new: dict[tuple, list[int]] = defaultdict(list)
    for i in sorted(ref_left):
        for k in keys(ref[i]):
            by_ref[k].append(i)
    for j in sorted(new_left):
        for k in keys(new[j]):
            by_new[k].append(j)
    ref_cand: dict[int, set[int]] = defaultdict(set)
    new_cand: dict[int, set[int]] = defaultdict(set)
    for k, rs in by_ref.items():
        for i in rs:
            for j in by_new.get(k, ()):
                ref_cand[i].add(j)
                new_cand[j].add(i)
    pairs = [
        (i, next(iter(js)))
        for i, js in sorted(ref_cand.items())
        if len(js) == 1 and new_cand[next(iter(js))] == {i}
    ]
    paired = {i for i, _ in pairs} | {j for _, j in pairs}
    ambiguous = sum(1 for i in ref_cand if i not in paired)
    ambiguous += sum(1 for j in new_cand if j not in paired)
    return pairs, ambiguous


def match_tiered(
    ref: Sequence[Any],
    new: Sequence[Any],
    key: Callable[[Any], tuple],
    tiers: list[tuple[str, KeysFn]],
) -> dict[str, Any]:
    """Exact matching (:func:`match_rows`), then each fallback tier on what is still unmatched."""
    m = match_rows(ref, new, key)
    tier_of = dict.fromkeys(m["pairs"], "exact")
    ref_left, new_left = set(m["ref_only"]), set(m["new_only"])
    ambiguous: dict[str, int] = {}
    for name, keys in tiers:
        pairs, ambiguous[name] = pair_unique(ref, new, ref_left, new_left, keys)
        for i, j in pairs:
            tier_of[(i, j)] = name
            ref_left.discard(i)
            new_left.discard(j)
    m["pairs"] = sorted(tier_of)
    m["tier"] = tier_of
    m["ref_only"], m["new_only"] = sorted(ref_left), sorted(new_left)
    m["ambiguous"] = ambiguous
    return m


def cell_class(a: Titre, b: Titre) -> str | None:
    """The class of a pair of titres, or None when both are missing (not a cell either side has)."""
    if a.is_missing and b.is_missing:
        return None
    if a.is_missing:
        return "new_only"
    if b.is_missing:
        return "ref_only"
    if a == b:
        return "equal"
    if a.type == b.type and a.type in (TitreType.REGULAR, TitreType.DODGY):
        return "numeric"
    return "threshold"


def _present_in(chart: Chart, rows: Sequence[int], cols: Sequence[int]) -> int:
    """Present cells in the given antigen rows (all columns) plus the given serum columns (all
    rows), each cell counted once."""
    rows_set, cols_set = set(rows), set(cols)
    n = 0
    for i, row in enumerate(chart.titres.table):
        for j, t in enumerate(row):
            if not t.is_missing and (i in rows_set or j in cols_set):
                n += 1
    return n


def _label(p: Antigen | Serum) -> str:
    return p.designation()


def chart_lab(chart: Chart) -> str:
    """The lab a chart's tables come from (``.ace`` info ``l``), or "" when it names none."""
    return str(chart.info.get("l") or "")


def compare(ref: Chart, new: Chart, lab: str | None = None) -> dict[str, Any]:
    """Compare the merged titre tables of two charts of one map (ref: shipped, new: af).

    ``lab`` is the map's lab, for the fallback tiers; by default the shipped chart's own. Returns
    a JSON-ready record. Counts of rows are antigens or sera; counts of cells are (antigen, serum)
    positions; see the module docstring for the classes."""
    lab = chart_lab(ref) if lab is None else lab
    ag = match_tiered(
        ref.antigens,
        new.antigens,
        antigen_key,
        [("lab_id", lab_id_keys(lab)), ("date", date_keys(lab))],
    )
    sr = match_tiered(ref.sera, new.sera, serum_key, [("serum_id", serum_id_keys(lab))])
    counts: Counter[str] = Counter()
    listed: dict[str, list[dict[str, str]]] = defaultdict(list)
    log2_steps: Counter[int] = Counter()
    max_log2 = 0.0
    rt, nt = ref.titres.table, new.titres.table
    for i, i2 in ag["pairs"]:
        for j, j2 in sr["pairs"]:
            a, b = rt[i][j], nt[i2][j2]
            cls = cell_class(a, b)
            if cls is None:
                continue
            counts[cls] += 1
            if cls == "numeric":
                d = abs(a.logged() - b.logged())
                log2_steps[round(d)] += 1
                max_log2 = max(max_log2, d)
            if cls != "equal" and len(listed[cls]) < LISTED:
                listed[cls].append(
                    {
                        "antigen": _label(ref.antigens[i]),
                        "serum": _label(ref.sera[j]),
                        "ref": str(a),
                        "new": str(b),
                    }
                )
    compared = sum(counts[c] for c in CELL_CLASSES)
    return {
        "unit": {"rows": "antigens / sera", "cells": "(antigen, serum) positions, present = not *"},
        "lab": lab,
        "antigens": _rows_record(ref.antigens, new.antigens, ag),
        "sera": _rows_record(ref.sera, new.sera, sr),
        "cells": {
            "compared": compared,
            **{c: counts[c] for c in CELL_CLASSES},
            "differ": compared - counts["equal"],
            # |log2 ref - log2 new| rounded to whole dilutions ("0" = under half a dilution)
            "numeric_log2_steps": {str(k): v for k, v in sorted(log2_steps.items())},
            "numeric_max_abs_log2": max_log2,
            "unmatched_rows": {
                "ref": _present_in(ref, ag["ref_only"], sr["ref_only"]),
                "new": _present_in(new, ag["new_only"], sr["new_only"]),
            },
            "listed": dict(listed),
        },
        "layers": {"ref": len(ref.titres.layers), "new": len(new.titres.layers)},
    }


def _rows_record(
    ref: Sequence[Antigen] | Sequence[Serum],
    new: Sequence[Antigen] | Sequence[Serum],
    m: dict[str, Any],
) -> dict[str, Any]:
    tiers = Counter(m["tier"].values())
    fallback = [(i, j) for (i, j), t in m["tier"].items() if t != "exact"]
    passage_differs = [(i, j) for i, j in fallback if ref[i].passage != new[j].passage]
    return {
        "ref": len(ref),
        "new": len(new),
        "matched": len(m["pairs"]),
        "matched_by": dict(sorted(tiers.items())),
        "ambiguous": m["ambiguous"],
        # A fallback pair differs in a field the exact key holds; these are its examples.
        "fallback_pairs_listed": [
            {"ref": _label(ref[i]), "new": _label(new[j]), "tier": m["tier"][(i, j)]}
            for i, j in fallback[:LISTED]
        ],
        "fallback_passage_differs": len(passage_differs),
        "ref_only": len(m["ref_only"]),
        "new_only": len(m["new_only"]),
        "ref_only_list": [_label(ref[i]) for i in m["ref_only"][:LISTED]],
        "new_only_list": [_label(new[j]) for j in m["new_only"][:LISTED]],
        "duplicated_keys": m["duplicated"],
        # A second copy of a point that ae told apart by annotating it DISTINCT has its own key
        # (the annotation is part of it), so it is not in duplicated_keys; counted here instead.
        "distinct": {"ref": sum(p.distinct for p in ref), "new": sum(p.distinct for p in new)},
    }


TABLE_CHECKS = (
    "antigen rows unmatched", "serum columns unmatched", "cells differ", "cells numeric",
    "cells threshold", "cells one side only",
)  # fmt: skip


def table_checks(res: dict[str, Any], limits: dict[str, float | None]) -> list[dict[str, Any]]:
    """Checks in the shape of :func:`af.report.compare.run.map_checks`; a check with no limit is
    reported, not gated. No limits are set yet: they are Sarah's to set once Feb is measured."""
    a, s, c = res["antigens"], res["sera"], res["cells"]
    values = {
        "antigen rows unmatched": float(a["ref_only"] + a["new_only"]),
        "serum columns unmatched": float(s["ref_only"] + s["new_only"]),
        "cells differ": float(c["differ"]),
        "cells numeric": float(c["numeric"]),
        "cells threshold": float(c["threshold"]),
        "cells one side only": float(c["ref_only"] + c["new_only"]),
    }
    checks = []
    for name in TABLE_CHECKS:
        limit = limits.get(name)
        ok = None if limit is None else values[name] <= limit
        checks.append({"check": name, "value": values[name], "limit": limit, "ok": ok})
    return checks
