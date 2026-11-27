"""A rebuilt map against the version it replaces: what moved, declared beside the store.

Maps are rebuilt from scratch and their differences are DECLARED, not engineered away (Sarah,
1 Oct 2026). Month to month that means a record per rebuilt map (notes/chains/MONTHLY-UPDATE.md
§4): stress before and after, a Procrustes fit of the previous layout onto the new one over the
points both maps share, how many points sit further apart than each reporting cut-off, every
point beyond the movers cut-off by name, and which points the new tables added or dropped.

Points pair by kind and designation, never by index: a rebuild appends points, but tables that
arrive late for an earlier date land mid-chart. A designation that occurs more than once on
either side pairs with nothing and is counted. The two stresses are only comparable when both
versions fitted the same problem (same tables inputs, same chain parameters); the record says
whether they did and, if not, which parameters differ.

The cut-offs are data (a thresholds TOML, each with its reason), not literals:

    [[apart]]
    distance = 0.5
    reason = "..."
    [movers]
    distance = 1.0
    reason = "..."

    python -m af.chain.continuity <chains root> <lab/group/variant> <version> <thresholds> <records>
        [--note TEXT]

writes ``<records>/<lab/group/variant>/<version>.continuity.json``; it refuses to overwrite.
``--note`` says why the record exists when it is not a month-to-month one (e.g. a one-off rebuild
on the same tables); it is recorded as ``context`` and read first.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from af.chain.seed import DRAWN, seed_projection
from af.chart.ace import read_chart
from af.chart.model import Chart
from af.chart.procrustes import procrustes
from af.util.artefacts import sha256_path
from af.util.config import ConfigError, load_config

# Options that change how hard the optimiser searches, not the map's problem: a pair differing
# only in these is still the same problem, and its stresses compare (the lower found more).
SEARCH_OPTIONS = ("resolve_best", "move_lower", "move_lower_rule")
REFINED_BEFORE_RECORDED = 5  # refine_best of every version published without the parameter

FIELDS = (
    "context: why this record exists when it is not month to month (--note), else null. "
    "stress: each map's own best stress; comparable only when same_problem is true. "
    "search_differ: options that change how hard the optimiser searches, not the problem "
    "(SEARCH_OPTIONS, and refine_best: how many rough starts were refined fine, 5 where a "
    "version does not record it), as [previous, new]; they leave same_problem true. "
    "numerics_differ: the optimiser's name for its arithmetic as [previous, new] when the two "
    "maps were made under different ones (null = not named, before it was), else null; it "
    "leaves same_problem true: the same stress function, but the two builds can end in "
    "different minima from the same starts. "
    "points: paired = same kind and designation once on each side; filled = the same point "
    "with its passage (antigen) or serum id (serum) filled in or emptied (same kind, name, "
    "reassortant, annotations; one candidate a side; the field empty on one side), fitted like "
    "paired points; added/removed = only in the new/previous map; ambiguous = designations "
    "occurring more than once on a side (not paired). "
    "procrustes: the previous layout fitted onto the new one (rotation, reflection, translation, "
    "no scaling) over paired and filled points connected in both; apart = counts beyond each "
    "cut-off. "
    "movers: every paired or filled point further apart than thresholds.movers, furthest first."
)


@dataclass(frozen=True)
class Cutoff:
    distance: float  # map units
    reason: str  # why this cut-off: a rule without its reason is a defect


@dataclass(frozen=True)
class Thresholds:
    apart: list[Cutoff]  # each one's count is reported
    movers: Cutoff  # every point further apart than this is listed by name


def load_thresholds(path: Path) -> Thresholds:
    t = load_config(path, Thresholds)
    problems = [
        f"{where}: {problem}"
        for where, c in [*((f"apart[{i}]", c) for i, c in enumerate(t.apart)), ("movers", t.movers)]
        for problem in (["distance must be > 0"] if not c.distance > 0 else [])
        + (["reason is empty"] if not c.reason.strip() else [])
    ]
    if not t.apart:
        problems.append("apart: at least one cut-off is needed")
    if problems:
        raise ConfigError(path, problems)
    return t


def _keys(chart: Chart) -> list[tuple[str, str]]:
    return [("antigen", a.designation()) for a in chart.antigens] + [
        ("serum", s.designation()) for s in chart.sera
    ]


def _bases(chart: Chart) -> list[tuple[tuple[str, str, str, tuple[str, ...]], str]]:
    """Each point without the field a later rebuild may fill (an antigen's passage, a serum's
    id), and that field."""
    return [
        (("antigen", a.name, a.reassortant, a.annotations), a.passage) for a in chart.antigens
    ] + [(("serum", s.name, s.reassortant, s.annotations), s.serum_id) for s in chart.sera]


def _filled(
    new: Chart, previous: Chart, left_new: list[int], left_prev: list[int]
) -> list[tuple[int, int]]:
    """Leftovers that are one point with its passage or serum id filled in (or emptied): same
    kind, name, reassortant and annotations, exactly one candidate on each side, and the field
    empty on at least one side. A merge that pairs a blank passage by name (STRICT_THEN_NAME) or a
    table whose blank serum id was filled would otherwise show the point as removed plus added."""
    bn, bp = _bases(new), _bases(previous)
    on_new = Counter(bn[i][0] for i in left_new)
    on_prev = {bp[j][0]: j for j in left_prev}
    once_prev = Counter(bp[j][0] for j in left_prev)
    return [
        (i, on_prev[bn[i][0]])
        for i in left_new
        if on_new[bn[i][0]] == 1
        and once_prev[bn[i][0]] == 1
        and not (bn[i][1] and bp[on_prev[bn[i][0]]][1])
    ]


def _named(keys: list[tuple[str, str]], kind: str) -> list[str]:
    return sorted(name for k, name in keys if k == kind)


def _side(keys: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "antigens": len(_named(keys, "antigen")),
        "sera": len(_named(keys, "serum")),
        "listed": {"antigens": _named(keys, "antigen"), "sera": _named(keys, "serum")},
    }


def continuity(new: Chart, previous: Chart, thresholds: Thresholds) -> dict[str, Any]:
    """`new` against `previous`, each by its best projection."""
    kn, kp = _keys(new), _keys(previous)
    cn, cp = Counter(kn), Counter(kp)
    ambiguous = sorted({k for k, n in cn.items() if n > 1} | {k for k, n in cp.items() if n > 1})
    where = {k: i for i, k in enumerate(kp) if cp[k] == 1}
    pairs = [(i, where[k]) for i, k in enumerate(kn) if cn[k] == 1 and k in where]
    filled = _filled(
        new,
        previous,
        [i for i, k in enumerate(kn) if k not in cp],
        [j for j, k in enumerate(kp) if k not in cn],
    )
    gone_new, gone_prev = {i for i, _ in filled}, {j for _, j in filled}
    added = [k for i, k in enumerate(kn) if k not in cp and i not in gone_new]
    removed = [k for j, k in enumerate(kp) if k not in cn and j not in gone_prev]
    n_paired = len(pairs)
    pairs += filled

    # both versions as drawn: #0 is the map each continues and a report shows (af.chain.seed.DRAWN)
    pn, pp = seed_projection(new, DRAWN), seed_projection(previous, DRAWN)
    a = np.asarray(pn.layout, dtype=float)[[i for i, _ in pairs]]
    b = np.asarray(pp.layout, dtype=float)[[j for _, j in pairs]]
    fit = procrustes(a, b)
    dist = fit.distances
    ok = ~np.isnan(dist)
    far = sorted(
        (
            (-float(d), i)  # furthest first; equal distances (stacked points) in chart order
            for (i, _), d in zip(pairs, dist, strict=True)
            if not np.isnan(d) and d > thresholds.movers.distance
        )
    )
    movers = [{"kind": kn[i][0], "point": kn[i][1], "distance": -d} for d, i in far]
    sn, sp = pn.stress_value, pp.stress_value
    return {
        "stress": {"new": sn, "previous": sp, "difference": sn - sp, "relative": (sn - sp) / sp},
        "points": {
            "new": len(kn),
            "previous": len(kp),
            "paired": n_paired,
            "filled": {
                "count": len(filled),
                "listed": [f"{kp[j][1]} -> {kn[i][1]}" for i, j in filled],
            },
            "added": _side(added),
            "removed": _side(removed),
            "ambiguous": {"count": len(ambiguous), "listed": [f"{k}: {n}" for k, n in ambiguous]},
        },
        "procrustes": {
            "compared": int(ok.sum()),
            "disconnected": int((~ok).sum()),
            "rmsd": fit.rmsd,
            "apart": [
                {"distance": c.distance, "count": int((dist[ok] > c.distance).sum())}
                for c in thresholds.apart
            ],
        },
        "movers": movers,
    }


# ---------------------------------------------------------------- the record beside the store


def _history(dataset_dir: Path, version: str) -> dict[str, Any]:
    entries = [
        json.loads(line) for line in (dataset_dir / "HISTORY.jsonl").read_text().splitlines()
    ]
    mine = [e for e in entries if e.get("version") == version and e.get("event") == "published"]
    if len(mine) != 1:
        raise ValueError(
            f"{dataset_dir}: version {version} is published {len(mine)} times in HISTORY.jsonl"
        )
    return mine[0]


def _chosen(version_dir: Path) -> Path:
    step = json.loads((version_dir / "chain.json").read_text())["steps"][-1]
    path = version_dir / step["directory"] / step["chosen_file"]
    if not path.is_file():
        raise FileNotFoundError(f"{version_dir}: chosen map {path} missing")
    return path


def _problem(version_dir: Path) -> dict[str, Any]:
    """The version's inputs and parameters, as the problem it fitted. An adopted or seeded map
    (af.chain.adopt) cites the chain whose layout it took as an input beside its tables; that
    map is where the search started (adopted_from, compared with the search settings), not part
    of the problem, so it is left out here or every such pair would read as other tables."""
    prov = json.loads((version_dir / "PROVENANCE.json").read_text())
    source = prov["parameters"].get("adopted_from")
    inputs = [i for i in prov["inputs"] if not (source and _is_source(i, source))]
    return {"inputs": inputs, "parameters": prov["parameters"]}


def _is_source(item: dict[str, Any], source: dict[str, Any]) -> bool:
    s = item.get("store") or {}
    return (s.get("kind"), s.get("dataset"), s.get("version")) == (
        "chains",
        source.get("dataset"),
        source.get("version"),
    )


def _search_apart(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The parameters without SEARCH_OPTIONS, and those options' values (absent = the value
    every chain had before the option existed)."""
    from af.chain.config import LATER_OPTIONS

    rest = dict(params)
    options = dict(rest.pop("options", None) or {})
    search = {k: options.pop(k, LATER_OPTIONS[k]) for k in SEARCH_OPTIONS}
    if options:  # options that held only search settings are no options
        rest["options"] = options
    return rest, search


def record(
    chains: Path,
    dataset: str,
    version: str,
    thresholds_path: Path,
    records: Path,
    note: str | None = None,
) -> dict[str, Any]:
    """The continuity record of `version` against its parent (HISTORY.jsonl's `parent`); `note`
    is the context a reader needs first, when the pair is not last month's map and this one's."""
    if note is not None and not note.strip():
        raise ValueError("--note is empty: give the context or leave it out")
    root = chains / dataset
    parent = _history(root, version).get("parent")
    if parent is None:
        raise ValueError(
            f"{dataset} {version}: no previous version (parent is None); nothing to compare"
        )
    vn, vp = root / "versions" / version, root / "versions" / parent
    new_path, prev_path = _chosen(vn), _chosen(vp)
    thresholds = load_thresholds(thresholds_path)
    pn, pp = _problem(vn), _problem(vp)
    (an, sn), (ap, sp) = _search_apart(pn["parameters"]), _search_apart(pp["parameters"])
    # the arithmetic is how the problem was computed, not the problem (as SEARCH_OPTIONS)
    numerics = [ap.pop("numerics", None), an.pop("numerics", None)]
    # likewise how many rough starts were refined fine; versions before it was recorded used 5
    before = REFINED_BEFORE_RECORDED
    refined = [ap.pop("refine_best", before), an.pop("refine_best", before)]
    # a finished map (af.chain.finish) is the same problem searched further from its parent's
    # layout: the rule is a search setting; where it came from is the record's parent anyway
    finish = [ap.pop("finish", None), an.pop("finish", None)]
    ap.pop("finished_from", None)
    an.pop("finished_from", None)
    # an adopted map (af.chain.adopt) is the same problem searched from another chain's layout:
    # the source is a search setting too
    adopted = [ap.pop("adopted_from", None), an.pop("adopted_from", None)]
    ap.pop("adopted_onto", None)
    an.pop("adopted_onto", None)
    seeded = [ap.pop("seeded_from", None), an.pop("seeded_from", None)]  # --seeded-from: likewise
    # the move-lower rule a map was made under (options.move_lower): a search setting with it
    lower_rule = [ap.pop("move_lower_rule", None), an.pop("move_lower_rule", None)]
    keys = sorted(set(an) | set(ap))
    differ = [k for k in keys if an.get(k) != ap.get(k)]
    search = {f"options.{k}": [sp[k], sn[k]] for k in SEARCH_OPTIONS if sp[k] != sn[k]}
    if refined[0] != refined[1]:
        search["refine_best"] = refined
    if finish[0] != finish[1]:
        search["finish"] = finish
    if adopted[0] != adopted[1]:
        search["adopted_from"] = adopted
    if seeded[0] != seeded[1]:
        search["seeded_from"] = seeded
    if lower_rule[0] != lower_rule[1]:
        search["move_lower_rule"] = lower_rule
    same = pn["inputs"] == pp["inputs"] and not differ
    drift = records / dataset / f"{parent}.tables-drift.json"
    from af.run.runtime import release_info

    release = release_info()
    return {
        "dataset": dataset,
        "version": version,
        "context": note,
        "map_sha256": sha256_path(new_path),
        "previous": {"version": parent, "map_sha256": sha256_path(prev_path)},
        "same_problem": same,
        "inputs_differ": pn["inputs"] != pp["inputs"],
        "parameters_differ": differ,
        "search_differ": search,
        "numerics_differ": numerics if numerics[0] != numerics[1] else None,
        "retires": str(drift.relative_to(records)) if drift.is_file() else None,
        "thresholds": {
            "path": str(thresholds_path),
            "sha256": sha256_path(thresholds_path),
            **asdict(thresholds),
        },
        **continuity(read_chart(new_path), read_chart(prev_path), thresholds),
        "method_note": (
            "rebuilt map against the version it replaces (MONTHLY-UPDATE §4), pairing points by "
            "designation; measured afterwards, read-only"
        ),
        "measured": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "measured_by": {
            "script": "af.chain.continuity",
            "release": release["commit"] if release else f"not a release ({sys.executable})",
        },
        "fields": FIELDS,
    }


def sentences(rec: dict[str, Any], *, movers: int = 8) -> list[str]:
    """What the record says, in words; `movers` are listed by name, all are counted."""
    s, p, f = rec["stress"], rec["points"], rec["procrustes"]
    prev = rec["previous"]["version"]
    out = [rec["context"]] if rec.get("context") else []  # records before --note have no key
    out += [
        f"Against the previous version {prev}: {p['paired']} points shared,"
        f" {p['added']['antigens']} antigens and {p['added']['sera']} sera added,"
        f" {p['removed']['antigens']} antigens and {p['removed']['sera']} sera gone"
        + (
            f", {p['filled']['count']} the same point with its passage or serum id filled in"
            if p["filled"]["count"]
            else ""
        )
        + (
            f", {p['ambiguous']['count']} designation"
            f"{'s' if p['ambiguous']['count'] != 1 else ''} repeated (not paired)"
            if p["ambiguous"]["count"]
            else ""
        )
        + "."
    ]
    if rec["same_problem"]:
        search = rec.get("search_differ") or {}  # records before 12 Oct 2026 have no key
        how = "; ".join(f"{k} {_setting(a)} -> {_setting(b)}" for k, (a, b) in search.items())
        arithmetic = rec.get("numerics_differ")  # records before the key: not named on either
        out.append(
            f"Same tables and parameters: stress {s['previous']:.3f} -> {s['new']:.3f}"
            f" ({s['relative']:+.2%})."
            + (
                f" Only the search differs ({how}): the same problem, searched harder."
                if how
                else ""
            )
            + (
                f" The optimiser's arithmetic differs ({_arithmetic(arithmetic[0])} ->"
                f" {_arithmetic(arithmetic[1])}): the same problem, but the two builds can end in"
                " different minima from the same starts."
                if arithmetic
                else ""
            )
        )
    else:
        why = ["the tables inputs"] if rec["inputs_differ"] else []
        why += (
            [f"parameters {', '.join(rec['parameters_differ'])}"]
            if rec["parameters_differ"]
            else []
        )
        out.append(
            f"Stress {s['previous']:.3f} -> {s['new']:.3f}, NOT comparable:"
            f" {' and '.join(why)} differ."
        )
    apart = ", ".join(f"{a['count']} more than {a['distance']:g}" for a in f["apart"])
    listed = ", ".join(f"{m['point']} {m['distance']:.2f}" for m in rec["movers"][:movers])
    cut = rec["thresholds"]["movers"]["distance"]
    if all(a["distance"] != cut for a in f["apart"]):  # else that count already says it
        apart += f"; {len(rec['movers'])} more than {cut:g}"
    out.append(
        f"Procrustes over {f['compared']} points: RMSD {f['rmsd']:.2f}; {apart}"
        + (f"; furthest: {listed}." if listed else ".")
    )
    if rec["retires"]:
        out.append(f"This rebuild retires the drift record {rec['retires']}.")
    return out


def _setting(value: Any) -> str:
    """A search setting as a reader wants it: a named rule by its name, the map a layout was
    adopted or seeded from (af.chain.adopt) by dataset@version, a finish rule by what it turns
    on."""
    if value is None:
        return "none"
    if isinstance(value, dict) and "name" in value:
        return str(value["name"])
    if isinstance(value, dict) and "dataset" in value and "version" in value:
        return f"{value['dataset']}@{value['version']}"
    if isinstance(value, dict):
        return ", ".join(k for k, v in value.items() if v is True) or "none"
    return str(value)


def _arithmetic(numerics: str | None) -> str:
    return numerics if numerics is not None else "not named"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m af.chain.continuity", description=__doc__.split("\n")[0]
    )
    parser.add_argument("chains", type=Path, help="the chains store root")
    parser.add_argument("dataset", help="lab/group/variant, e.g. labx/h3/merged")
    parser.add_argument("version", help="the rebuilt map's version")
    parser.add_argument("thresholds", type=Path, help="the cut-offs TOML")
    parser.add_argument("records", type=Path, help="records directory beside the store")
    parser.add_argument("--note", help="why this record exists, when not month to month")
    args = parser.parse_args(argv)
    out = args.records / args.dataset / f"{args.version}.continuity.json"
    if out.exists():
        raise FileExistsError(f"{out} exists; continuity records are never overwritten")
    rec = record(args.chains, args.dataset, args.version, args.thresholds, args.records, args.note)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(out)
    print(out)
    for line in sentences(rec):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
