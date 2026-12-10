"""Titre-table comparison: the table af built for a map against the shipped chart's table.

A map difference is either different data or a different method. The figure comparison
(:mod:`af.report.compare.maps`) cannot tell them apart, because a figure (an I7) carries no
titres. This compares the charts themselves, cell by cell, so a displacement can be traced to
the titres that moved it, or cleared of them.

**Rows are matched as shipped, bug for bug.** An antigen is keyed first on (name, annotations,
reassortant, passage) and a serum on (name, annotations, reassortant, serum id), as the
chart holds them: the within-chart identity of :func:`af.chart.merge.antigen_key`, except that the
passage is compared in ae's spelling (:mod:`af.report.compare.passage_key`, Q661), because ae
rewrites passage text on reading a chart and af keeps the lab's.
This is a different job from the figure matcher (``maps.point_key``), which keys
drawn points (I7s carry no titres) and forgives spelling on purpose.

af writes some fields in its own convention where ae rewrote them (the lab's spelling of a place,
the lab's passage text, the lab's name before a serum id and as a serum annotation), so rows the
exact key leaves over go through **declared fallback tiers**, each counted (``matched_by``):
antigens by a lab sample id they share, then by the antigen's own date (the chart's ``D`` field,
the date the table gives); sera by serum id less the map's lab token. Each tier keys on the name
with spacing and punctuation dropped, the reassortant and the annotations **raw** but for a
lab-name token, so an annotation fault (a stray bracket) still separates rows. The passage is not
in a fallback key; pairs whose passages differ are counted, and their cells reported apart. A
tier pairs only rows its key ties one-to-one; the others are counted as ambiguous and go on to
the next tier, and are unmatched if none pairs them. Unmatched rows are counted and listed,
never dropped.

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
from pathlib import Path
from typing import Any

from af.chart.ace import read_chart
from af.chart.merge import chart_layers
from af.chart.model import Antigen, Chart, Layer, Serum
from af.chart.titre import Titre, TitreType
from af.map.build import chain_input_chart
from af.report.compare.maps import spelling_key
from af.report.compare.passage_key import passage_key
from af.store import Store

RowKey = tuple[Any, ...]


def antigen_key(a: Antigen) -> tuple:
    """(name, annotations, reassortant, passage) with the name's case folded and the passage in
    ae's spelling (Q661).

    :func:`af.chart.merge.antigen_key` is the within-chart identity and keeps the text as written;
    this is the comparison's key only, on both sides, so ``MDCK1, SIAT1`` and ``MDCK1/SIAT1`` are
    one passage. Occurrences are still counted per key, so duplicates stay duplicates."""
    return (a.name.upper(), " ".join(a.annotations), a.reassortant, passage_key(a.passage))


def serum_key(s: Serum) -> tuple:
    """(name, annotations, reassortant, serum id) with the name's letter case folded (Q661).

    ae upper-cases a location; af keeps the table's case. Only case is folded here: spelling and
    punctuation are the fallback tiers' business, and everything else is compared as held."""
    return (s.name.upper(), " ".join(s.annotations), s.reassortant, s.serum_id)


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


def lab_tokens(lab: str) -> set[str]:
    """The lab names a chart's lab field holds, upper-cased: a merged chart may join the
    spellings of its tables with ``+`` (``LAB+Lab``)."""
    return {x.strip().upper() for x in lab.split("+") if x.strip()}


def _without_lab(annotations: Sequence[str], lab: str) -> tuple[str, ...]:
    """Annotations less one that is the map's own lab name (af marks a lab's sera with it, ae
    does not); every other annotation kept raw, so bracket and spelling faults still separate."""
    labs = lab_tokens(lab)
    return tuple(x for x in annotations if x.upper() not in labs)


def _id_without_lab(serum_id: str, lab: str) -> str:
    """A serum id less a leading token that is the map's lab (``NIID CELL NO.4`` -> ``CELL NO.4``),
    as :func:`af.report.compare.maps.drop_lab_token` does for figures."""
    head, _, rest = serum_id.partition(" ")
    return rest if rest and head.upper() in lab_tokens(lab) else serum_id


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
) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Pairs of left-over rows that one fallback key ties together and nothing else does, and the
    ambiguous rows of each side.

    A row pairs only when every key it shares leads to the same single partner, and that partner
    sees only it; otherwise it stays unpaired by this tier and is ambiguous. An ambiguous row goes
    on to the next tier, and is unmatched if no tier pairs it.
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
    ref_paired, new_paired = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, set(ref_cand) - ref_paired, set(new_cand) - new_paired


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
    ambiguous_rows: dict[str, tuple[set[int], set[int]]] = {}
    for name, keys in tiers:
        pairs, amb_ref, amb_new = pair_unique(ref, new, ref_left, new_left, keys)
        ambiguous[name] = len(amb_ref) + len(amb_new)  # rows, both sides together
        ambiguous_rows[name] = (amb_ref, amb_new)
        for i, j in pairs:
            tier_of[(i, j)] = name
            ref_left.discard(i)
            new_left.discard(j)
    m["pairs"] = sorted(tier_of)
    m["tier"] = tier_of
    m["ref_only"], m["new_only"] = sorted(ref_left), sorted(new_left)
    m["ambiguous"] = ambiguous
    m["ambiguous_rows"] = ambiguous_rows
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


def match_charts(ref: Chart, new: Chart, lab: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Antigen and serum matches (:func:`match_tiered`) with this module's declared tiers."""
    ag = match_tiered(
        ref.antigens,
        new.antigens,
        antigen_key,
        [("lab_id", lab_id_keys(lab)), ("date", date_keys(lab))],
    )
    sr = match_tiered(ref.sera, new.sera, serum_key, [("serum_id", serum_id_keys(lab))])
    return ag, sr


def compare(ref: Chart, new: Chart, lab: str | None = None) -> dict[str, Any]:
    """Compare the merged titre tables of two charts of one map (ref: shipped, new: af).

    ``lab`` is the map's lab, for the fallback tiers; by default the shipped chart's own. Returns
    a JSON-ready record. Counts of rows are antigens or sera; counts of cells are (antigen, serum)
    positions; see the module docstring for the classes."""
    lab = chart_lab(ref) if lab is None else lab
    ag, sr = match_charts(ref, new, lab)
    counts: Counter[str] = Counter()
    listed: dict[str, list[dict[str, str]]] = defaultdict(list)
    log2_steps: Counter[int] = Counter()
    max_log2 = 0.0
    # Cells split by the tiers that paired their row and column, and, for rows or columns paired
    # by a fallback tier with a different passage, on their own: if those cells agree, the
    # passage difference is labelling, not a wrong pair (egg and cell isolates of one strain).
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)
    passage_differs: dict[str, Counter[str]] = {"antigen": Counter(), "serum": Counter()}
    ag_pd = _passage_differs_pairs(ref.antigens, new.antigens, ag)
    sr_pd = _passage_differs_pairs(ref.sera, new.sera, sr)
    rt, nt = ref.titres.table, new.titres.table
    for i, i2 in ag["pairs"]:
        for j, j2 in sr["pairs"]:
            a, b = rt[i][j], nt[i2][j2]
            cls = cell_class(a, b)
            if cls is None:
                continue
            counts[cls] += 1
            by_tier[f"antigen {ag['tier'][(i, i2)]}, serum {sr['tier'][(j, j2)]}"][cls] += 1
            if (i, i2) in ag_pd:
                passage_differs["antigen"][cls] += 1
            if (j, j2) in sr_pd:
                passage_differs["serum"][cls] += 1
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
            "by_tier": {t: _classes(c) for t, c in sorted(by_tier.items())},
            "fallback_passage_differs": {k: _classes(c) for k, c in passage_differs.items()},
            "listed": dict(listed),
        },
        "layers": {"ref": len(ref.titres.layers), "new": len(new.titres.layers)},
    }


Contents = list[tuple[Layer, int]]  # distinct layer contents of one source id, with copy counts


def distinct_layers(layers: Sequence[Layer], ids: Sequence[str]) -> dict[str, Contents]:
    """Each source id's distinct layer contents, in first-seen order, with how many copies of
    each the chart holds. An incremental merge that takes in a previous chart can hold one
    table's layer many times over; the copies weigh in the merged value, so they are counted."""
    out: dict[str, Contents] = defaultdict(list)
    for layer, k in zip(layers, ids, strict=True):
        for n, (seen, copies) in enumerate(out[k]):
            if seen == layer:
                out[k][n] = (seen, copies + 1)
                break
        else:
            out[k].append((layer, 1))
    return out


def _pair_contents(
    rc: Contents, nc: Contents, agm: dict[int, int], srm: dict[int, int]
) -> list[tuple[int, int]]:
    """One-to-one pairs (ref content, new content) of one id, the most agreeing first: the
    pairing that takes each distinct table version to its counterpart, not to a rank."""

    def agree(R: Layer, N: Layer) -> int:
        return sum(
            1 for (i, j), t in R.items() if i in agm and j in srm and N.get((agm[i], srm[j])) == t
        )

    scored = sorted(
        ((agree(R, N), a, b) for a, (R, _) in enumerate(rc) for b, (N, _) in enumerate(nc)),
        key=lambda x: (-x[0], x[1], x[2]),
    )
    pairs, used_r, used_n = [], set(), set()
    for _, a, b in scored:
        if a not in used_r and b not in used_n:
            pairs.append((a, b))
            used_r.add(a)
            used_n.add(b)
    return sorted(pairs)


def compare_layers(
    ref: Chart,
    new: Chart,
    ref_ids: Sequence[str],
    new_ids: Sequence[str],
    lab: str | None = None,
) -> dict[str, Any]:
    """Compare the two charts' layers (one per source table), paired by source id.

    ``ref_ids`` / ``new_ids`` name each chart's layers in order (normally the source table's
    date). Identical copies of a layer are collapsed and counted (:func:`distinct_layers`); an
    id's distinct contents pair one-to-one, the most agreeing first. Rows are matched as in
    :func:`compare`. The unit is the **reading**: one titre of one distinct layer, at one
    (antigen, serum) position. A merged cell that differs is traced to its readings: a reading
    one side has and the other lacks, or a reading that differs, is a data difference in a named
    layer; the same readings held in different numbers of copies is a weighting difference; the
    same readings, once each, merged differently is a method difference."""
    lab = chart_lab(ref) if lab is None else lab
    ag, sr = match_charts(ref, new, lab)
    agm, srm = dict(ag["pairs"]), dict(sr["pairs"])
    ia, isr = _inverse(agm), _inverse(srm)
    rl, nl = chart_layers(ref), chart_layers(new)
    if len(rl) != len(ref_ids) or len(nl) != len(new_ids):
        raise ValueError(
            f"layer ids do not fit: ref {len(rl)} layers, {len(ref_ids)} ids; "
            f"new {len(nl)} layers, {len(new_ids)} ids"
        )
    rd, nd = distinct_layers(rl, ref_ids), distinct_layers(nl, new_ids)
    layers: dict[str, dict[str, int]] = {}
    total: Counter[str] = Counter()
    one_side: Counter[str] = Counter()
    ref_only_layers, new_only_layers = [], []
    # tags per merged cell (ref position), for tracing the merged differences
    trace: dict[tuple[int, int], set[str]] = defaultdict(set)
    copies_differ: set[tuple[int, int]] = set()
    for k in sorted(set(rd) | set(nd)):
        rc, nc = rd.get(k, []), nd.get(k, [])
        pairs = _pair_contents(rc, nc, agm, srm)
        for a, b in pairs:
            (R, r_copies), (N, n_copies) = rc[a], nc[b]
            label = k if len(rc) == 1 and len(nc) == 1 else f"{k}#{a}"
            c: Counter[str] = Counter()
            mapped = {}
            for i, j in R:
                if i in agm and j in srm:
                    mapped[(agm[i], srm[j])] = (i, j)
                else:
                    c["ref_unmatched_rows"] += 1
            for (i2, j2), (i, j) in mapped.items():
                cls = cell_class(R[(i, j)], N.get((i2, j2), Titre.parse("*")))
                if cls:
                    c[cls] += 1
                    if cls != "equal":
                        trace[(i, j)].add(f"{label}: {cls}")
                    elif r_copies != n_copies:
                        copies_differ.add((i, j))
            for i2, j2 in N:
                if i2 not in ia or j2 not in isr:
                    c["new_unmatched_rows"] += 1
                elif (i2, j2) not in mapped:
                    c["new_only"] += 1
                    trace[(ia[i2], isr[j2])].add(f"{label}: new_only")
            entry = {x: c[x] for x in sorted(c)}
            if r_copies != 1 or n_copies != 1:
                entry["copies_ref"], entry["copies_new"] = r_copies, n_copies
            layers[label] = entry
            total.update(c)
        # a layer one side has and the other lacks: a reading of it in matched rows that a
        # paired layer of the same id and side also holds is a copy (an earlier version of the
        # table, a subset of it); any other is a reading the other side does not have
        r_paired = [rc[a][0] for a, _ in pairs]
        n_paired = [nc[b][0] for _, b in pairs]
        for a in sorted(set(range(len(rc))) - {a for a, _ in pairs}):
            ref_only_layers.append(f"{k}#{a}" if len(rc) > 1 else k)
            for (i, j), t in rc[a][0].items():
                if i in agm and j in srm:
                    if any(P.get((i, j)) == t for P in r_paired):
                        one_side["ref_copies"] += 1
                        copies_differ.add((i, j))
                    else:
                        one_side["ref"] += 1
                        trace[(i, j)].add(f"{k}: ref-only layer")
        for b in sorted(set(range(len(nc))) - {b for _, b in pairs}):
            new_only_layers.append(f"{k}#{b}" if len(nc) > 1 else k)
            for (i2, j2), t in nc[b][0].items():
                if i2 in ia and j2 in isr:
                    if any(P.get((i2, j2)) == t for P in n_paired):
                        one_side["new_copies"] += 1
                        copies_differ.add((ia[i2], isr[j2]))
                    else:
                        one_side["new"] += 1
                        trace[(ia[i2], isr[j2])].add(f"{k}: new-only layer")
    traced: Counter[str] = Counter()
    rt, nt = ref.titres.table, new.titres.table
    for i, i2 in ag["pairs"]:
        for j, j2 in sr["pairs"]:
            cls = cell_class(rt[i][j], nt[i2][j2])
            if cls in (None, "equal"):
                continue
            if trace.get((i, j)):
                why = "readings differ"
            elif (i, j) in copies_differ:
                why = "copies differ"
            else:
                why = "same readings"
            traced[f"{cls}: {why}"] += 1
    return {
        "unit": "readings: one titre of one distinct layer at one (antigen, serum) position",
        "layers_held": {"ref": len(rl), "new": len(nl)},
        "distinct_layers": {
            "ref": sum(len(v) for v in rd.values()),
            "new": sum(len(v) for v in nd.values()),
        },
        "paired_layers": len(layers),
        "ref_only_layers": ref_only_layers,
        "new_only_layers": new_only_layers,
        # readings in matched rows from the layers on one side only: new data, or copies of a
        # reading a paired layer of the same id holds
        "one_side_layer_readings": {
            x: one_side[x] for x in ("ref", "ref_copies", "new", "new_copies")
        },
        "total": {x: total[x] for x in sorted(total)},
        # layers where a reading of matched rows differs or is on one side only; readings in
        # unmatched rows are a membership difference, counted in every layer's own entry
        "differing_layers": {k: v for k, v in layers.items() if set(v) & set(CELL_CLASSES[1:])},
        "layers": layers,
        # each merged cell that differs (in matched rows), by what its readings show
        "merged_cells_traced": dict(sorted(traced.items())),
    }


def _inverse(pairs: dict[int, int]) -> dict[int, int]:
    return {v: k for k, v in pairs.items()}


def _classes(c: Counter[str]) -> dict[str, int]:
    return {"compared": sum(c[k] for k in CELL_CLASSES), **{k: c[k] for k in CELL_CLASSES}}


def _passage_differs_pairs(
    ref: Sequence[Antigen] | Sequence[Serum],
    new: Sequence[Antigen] | Sequence[Serum],
    m: dict[str, Any],
) -> set[tuple[int, int]]:
    """Pairs made by a fallback tier whose two rows have different passages."""
    return {
        (i, j)
        for (i, j), t in m["tier"].items()
        if t != "exact" and passage_key(ref[i].passage) != passage_key(new[j].passage)
    }


def _ambiguous_outcome(m: dict[str, Any]) -> dict[str, Any]:
    """What became of each tier's ambiguous rows: paired by a later tier, or left unmatched."""
    ref_paired = {i for i, _ in m["pairs"]}
    new_paired = {j for _, j in m["pairs"]}
    out = {}
    for tier, (amb_ref, amb_new) in m["ambiguous_rows"].items():
        out[tier] = {
            "ref": len(amb_ref),
            "new": len(amb_new),
            "ref_paired_by_later_tier": len(amb_ref & ref_paired),
            "new_paired_by_later_tier": len(amb_new & new_paired),
            "ref_unmatched": len(amb_ref - ref_paired),
            "new_unmatched": len(amb_new - new_paired),
        }
    return out


def _rows_record(
    ref: Sequence[Antigen] | Sequence[Serum],
    new: Sequence[Antigen] | Sequence[Serum],
    m: dict[str, Any],
) -> dict[str, Any]:
    tiers = Counter(m["tier"].values())
    fallback = [(i, j) for (i, j), t in m["tier"].items() if t != "exact"]
    passage_differs = _passage_differs_pairs(ref, new, m)
    return {
        "ref": len(ref),
        "new": len(new),
        "matched": len(m["pairs"]),
        "matched_by": dict(sorted(tiers.items())),
        "ambiguous": m["ambiguous"],
        "ambiguous_outcome": _ambiguous_outcome(m),
        # A fallback pair differs in a field the exact key holds; these are its examples.
        "fallback_pairs_listed": [
            {"ref": _label(ref[i]), "new": _label(new[j]), "tier": m["tier"][(i, j)]}
            for i, j in fallback[:LISTED]
        ],
        "fallback_passage_differs": len(passage_differs),
        "fallback_passage_differs_by_tier": dict(
            sorted(Counter(m["tier"][p] for p in passage_differs).items())
        ),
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


# ----------------------------------------------------------------------
# the comparison report (af.report.compare.run): one "table/" row per map figure


def table_slot(map_slot: str) -> str:
    """The row a map figure's titre-table comparison is reported under: ``map/x`` -> ``table/x``."""
    return "table/" + map_slot.split("/", 1)[1]


def figure_charts(
    new_i7: dict[str, Any], ref_i7: dict[str, Any], store: Store | None
) -> tuple[Chart, Chart, dict[str, Any]]:
    """The two charts behind a map figure: the shipped one the reference I7 names, and the chain
    chart af drew, read back by its recorded store version and hash; and a record of which they
    were. Raises ValueError with the reason when either cannot be had (af drew a stand-in chart,
    or no store was given)."""
    chain = new_i7.get("provenance", {}).get("inputs", {}).get("chain")
    if chain is None:
        raise ValueError("af drew a stand-in chart, not a chain: no table of its own")
    if store is None:
        raise ValueError("no store given (--store): af's chart cannot be read")
    ref_path = ref_i7.get("provenance", {}).get("chart")
    if not ref_path or not Path(ref_path).is_file():
        raise ValueError(f"reference chart not found: {ref_path!r}")
    new_chart, ace = chain_input_chart(store, chain)
    charts = {
        "reference": str(ref_path),
        "af": {
            "chain": f"{chain['kind']}/{chain['dataset']}@{chain['version']}",
            "until_table": chain.get("until_table"),
            "chart": str(ace),
            "sha256": chain["sha256"],
        },
    }
    return read_chart(Path(ref_path)), new_chart, charts


def compare_figure(ref: Chart, new: Chart) -> dict[str, Any]:
    """:func:`compare`, and :func:`compare_layers` by source date when both charts date every
    layer; otherwise the record says why the layers were not compared."""
    res = compare(ref, new)
    rl, nl = chart_layers(ref), chart_layers(new)
    ref_ids, new_ids = ref.source_dates(), new.source_dates()
    if len(ref_ids) == len(rl) and len(new_ids) == len(nl) and all(ref_ids) and all(new_ids):
        res["layers_compared"] = compare_layers(ref, new, ref_ids, new_ids)
    else:
        res["layers_compared"] = {
            "not_compared": f"layers not dated one to one: ref {len(rl)} layers, "
            f"{len(ref_ids)} dates; new {len(nl)} layers, {len(new_ids)} dates"
        }
    return res


def table_lines(rows: list[dict[str, Any]]) -> list[str]:
    """COMPARISON.md lines for the table rows."""
    lines = [
        "| Table slot | Status | antigens matched / ref / new | sera matched / ref / new | "
        + " | ".join(TABLE_CHECKS)
        + " |",
        "|---|---|---|---|" + "---|" * len(TABLE_CHECKS),
    ]
    for row in rows:
        checks = row.get("table_checks", [])
        if not checks:
            lines.append(f"| {row['slot']} | {row['status']} | | |" + " |" * len(TABLE_CHECKS))
            continue
        a, s = row["detail"]["antigens"], row["detail"]["sera"]
        values = " | ".join(f"{c['value']:g}" for c in checks)
        lines.append(
            f"| {row['slot']} | {row['status']} | {a['matched']} / {a['ref']} / {a['new']} | "
            f"{s['matched']} / {s['ref']} / {s['new']} | {values} |"
        )
    return lines
